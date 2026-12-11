const MARKER='/* TRUEFF_MAIN_NATIVE_POSE_HISTORY_0105 */';

/** CPU reference for the exact globalTransformInterpolate kernel. This
 * function is embedded into the patched engine so tests and runtime share
 * one interpolation implementation rather than two near-equivalents. */
export function interpolateNativeTransform(previous,current,alpha,out=new Float32Array(12)){
 if(!previous||!current||previous.length<12||current.length<12||!Number.isFinite(alpha))return;
 for(let i=0;i<12;i++)out[i]=previous[i]*(1-alpha)+current[i]*alpha;
 let dot=0;for(let i=4;i<8;i++)dot+=previous[i]*current[i];
 const flip=dot<0?-1:1;let length=0;
 for(let i=4;i<8;i++){const value=previous[i]*flip*(1-alpha)+current[i]*alpha;out[i]=value;length+=value*value;}
 length=Math.sqrt(length);for(let i=4;i<8;i++)out[i]=length>1e-12?out[i]/length:i===7?1:0;
 return out.every(Number.isFinite)?out:undefined;
}

/** Install the CPU mirror of Shallot's native previous/current transform
 * history. The mirror is populated at the fixed-tick boundary and sampled
 * with the same alpha, shortest-path quaternion nlerp, normalization and
 * reset/promotion decisions as the GPU kernel. */
export function transformGlobalTransformHistory(source){
 if(source.includes(MARKER))return source;
 const interfaceAnchor='    historyDiscarded: boolean;\n    commitOnSubmit: () => void;';
 if(source.split(interfaceAnchor).length!==2)throw Error('MAIN native pose history: runtime interface changed');
 source=source.replace(interfaceAnchor,`    historyDiscarded: boolean;
    /** Dense CPU mirror of the native previous endpoint, sharing current row assignment. */
    sourcePrevious: Float32Array;
    /** One byte per dense row; zero means native history is not authoritative yet. */
    sourcePreviousValid: Uint8Array;
    /** Source-table generation represented by sourcePrevious. */
    sourcePreviousGeneration: number;
    commitOnSubmit: () => void;`);
 const initAnchor='            historyDiscarded: false,\n            commitOnSubmit: () => {';
 if(source.split(initAnchor).length!==2)throw Error('MAIN native pose history: runtime initializer changed');
 source=source.replace(initAnchor,`            historyDiscarded: false,
            sourcePrevious: new Float32Array(0),
            sourcePreviousValid: new Uint8Array(0),
            sourcePreviousGeneration: -1,
            commitOnSubmit: () => {`);
 const startAnchor='        captureCurrent(world, 0);\n        // These rows are now carried by phase 0, not the earlier phase 1.';
 if(source.split(startAnchor).length!==2)throw Error('MAIN native pose history: fixed-start capture changed');
 source=source.replace(startAnchor,`        captureCurrent(world, 0);
        captureNativePhase0(runtime);
        // These rows are now carried by phase 0, not the earlier phase 1.`);
 const helperAnchor='/** Captures initial derived placement before every ordinary fixed system. */';
 if(source.split(helperAnchor).length!==2)throw Error('MAIN native pose history: fixed-start owner changed');
 const helpers=`${MARKER}
${interpolateNativeTransform.toString().replace('previous,current,alpha,out=', 'previous:Float32Array,current:Float32Array,alpha:number,out:Float32Array=')}
 function ensureNativeHistory(runtime: GlobalTransformRuntime): boolean {
    const current = runtime.current, length = runtime.source.length;
    if (!current) return false;
    if (runtime.sourcePreviousGeneration === current.generation && runtime.sourcePrevious.length >= length)
        return false;
    const oldPrevious = runtime.sourcePrevious, oldValid = runtime.sourcePreviousValid;
    const previous = new Float32Array(length), valid = new Uint8Array(Math.ceil(length / 12));
    previous.set(oldPrevious.subarray(0, Math.min(oldPrevious.length, length)));
    valid.set(oldValid.subarray(0, Math.min(oldValid.length, valid.length)));
    runtime.sourcePrevious = previous;
    runtime.sourcePreviousValid = valid;
    runtime.sourcePreviousGeneration = current.generation;
    return true;
}
 function copyCurrentToNativeHistory(runtime: GlobalTransformRuntime): void {
    ensureNativeHistory(runtime);
    runtime.sourcePrevious.set(runtime.source.subarray(0, runtime.sourcePrevious.length));
    runtime.sourcePreviousValid.fill(1, 0, Math.ceil(runtime.source.length / 12));
}
 function copyNativeRangeToHistory(runtime: GlobalTransformRuntime, startBytes: number, sizeBytes: number): void {
    ensureNativeHistory(runtime);
    const start = Math.max(0, Math.floor(startBytes / 4)), end = Math.min(runtime.source.length, start + Math.floor(sizeBytes / 4));
    if (end <= start) return;
    runtime.sourcePrevious.set(runtime.source.subarray(start, end), start);
    runtime.sourcePreviousValid.fill(1, Math.floor(start / 12), Math.ceil(end / 12));
}
 function captureNativePhase0(runtime: GlobalTransformRuntime): void {
    const current = runtime.current;
    if (!current) return;
    const firstCapture = runtime.sourcePreviousGeneration < 0, rebuilt = ensureNativeHistory(runtime);
    if (firstCapture || rebuilt || runtime.historyNeedsPromotion || runtime.ranges[1]! > 0) {
        copyCurrentToNativeHistory(runtime);
        return;
    }
    copyNativeRangeToHistory(runtime, runtime.ranges[0]!, runtime.ranges[1]!);
}
 function selectNativePreviousSource(runtime: GlobalTransformRuntime, marks: Uint32Array): void {
    if (runtime.historyDiscarded) copyCurrentToNativeHistory(runtime);
    const current = runtime.current;
    if (!current) return;
    ensureNativeHistory(runtime);
    for (let word = 0; word < marks.length; word++) {
        for (let bits = marks[word]!; bits !== 0; bits &= bits - 1) {
            const eid = (word << 5) | (31 - Math.clz32(bits & -bits)), row = current.rowIndex(eid);
            if (row < 0) continue;
            copyNativeRangeToHistory(runtime, row * current.rowBytes, current.rowBytes);
        }
    }
}
/** Read the exact transform consumed by globalTransformInterpolate for this
 * draw. No GPU readback or endpoint AABB approximation is involved. */
export function readNativeInterpolatedGlobalTransform(world: World, eid: number, out: Float32Array): boolean {
    if (out.length < 12) return false;
    const runtime = world.resource(GlobalTransformHistory), current = runtime.current;
    if (!current) return false;
    const row = current.rowIndex(eid), offset = row * 12, alpha = world.time.fixedAlpha;
    if (row < 0 || row >= runtime.sourcePreviousValid.length || runtime.sourcePreviousValid[row] === 0) return false;
    const currentValue = runtime.source.subarray(offset, offset + 12), previous = runtime.sourcePrevious.subarray(offset, offset + 12);
    if (currentValue.length !== 12 || !currentValue.every(Number.isFinite) || !previous.every(Number.isFinite) || !Number.isFinite(alpha)) return false;
    return interpolateNativeTransform(previous, currentValue, alpha, out) !== undefined;
}
/** True only while this row's native previous/current endpoints differ. */
export function isNativeGlobalTransformInterpolating(world: World, eid: number): boolean {
    const runtime = world.resource(GlobalTransformHistory), current = runtime.current;
    if (!current) return false;
    const row = current.rowIndex(eid), offset = row * 12;
    if (row < 0 || row >= runtime.sourcePreviousValid.length || runtime.sourcePreviousValid[row] === 0) return false;
    const currentValue = runtime.source.subarray(offset, offset + 12), previous = runtime.sourcePrevious.subarray(offset, offset + 12);
    for (const index of [0, 1, 2, 4, 5, 6, 7, 8, 9, 10]) if (currentValue[index] !== previous[index]) return true;
    return false;
}

`;
 source=source.replace(helperAnchor,helpers+helperAnchor);
 const phaseAnchor='    if (runtime.tickCount) {\n        const phase0Copied = copyPhase(world, encoder, 0);';
 if(source.split(phaseAnchor).length!==2)throw Error('MAIN native pose history: phase-0 copy owner changed');
 source=source.replace(phaseAnchor,'    if (runtime.tickCount) {\n        const phase0Copied = copyPhase(world, encoder, 0);');
 const selectAnchor='    if (copyPhase(world, encoder, 1, discontinuities)) historyNeedsPromotion = true;\n    runtime.historyPromotionOnSubmit = historyNeedsPromotion;';
 if(source.split(selectAnchor).length!==2)throw Error('MAIN native pose history: history submit owner changed');
 source=source.replace(selectAnchor,'    if (copyPhase(world, encoder, 1, discontinuities)) historyNeedsPromotion = true;\n    selectNativePreviousSource(runtime, discontinuities);\n    runtime.historyPromotionOnSubmit = historyNeedsPromotion;');
 return source;
}
