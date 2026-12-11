import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

/** The only engine source revision accepted by this durable transform. */
export const WORLD_ABORT_VERSION = "0.10.5";
export const WORLD_ABORT_MARKER = "/* TRUEFF_MAIN_FRAME_ABORT_0105 */";
export const WORLD_ABORT_TARGET = "src/engine/ecs/world.ts";

function once(source, anchor, replacement, label) {
    const count = source.split(anchor).length - 1;
    if (count !== 1) {
        throw new Error(`MAIN frame-abort anchor ${label} expected once, found ${count}`);
    }
    return source.replace(anchor, replacement);
}

const abortFields = `    private readonly _frameAbortCallbacks: (((encoder: GPUCommandEncoder | undefined) => void) | undefined)[] = [];
    private _frameAbortCallbackCount = 0;`;

const abortRegistration = `
    /** Register rollback for this draw group. The callback receives the exact
     * encoder that was discarded, if one was opened. It must not throw: the
     * original draw error owns the frame failure surface. */
    onFrameAbort(callback: (encoder: GPUCommandEncoder | undefined) => void): void {
        if (!this._inDrawGroup)
            throw new Error(
                "World.onFrameAbort is available only during the draw group of step()",
            );
        if (this._disposed) throw new Error("World.onFrameAbort: world is disposed");
        this._frameAbortCallbacks[this._frameAbortCallbackCount++] = callback;
    }
`;

const abortMethods = `
    private runFrameAbortCallbacks(encoder: GPUCommandEncoder | undefined): void {
        const count = this._frameAbortCallbackCount;
        this._frameAbortCallbackCount = 0;
        try {
            for (let i = 0; i < count; i++) {
                const callback = this._frameAbortCallbacks[i];
                this._frameAbortCallbacks[i] = undefined;
                try { callback?.(encoder); } catch { /* preserve the draw error */ }
            }
        } finally {
            for (let i = 0; i < count; i++) this._frameAbortCallbacks[i] = undefined;
        }
    }

    private resetFrameAbortCallbacks(): void {
        for (let i = 0; i < this._frameAbortCallbackCount; i++)
            this._frameAbortCallbacks[i] = undefined as never;
        this._frameAbortCallbackCount = 0;
    }
`;


// A throw from finish() or queue.submit() means this draw encoder never reached the
// queue (submit has no exceptions after WebIDL argument conversion). It is rolled back
// exactly like a failed draw body, for that exact encoder, and the original error is
// rethrown. Everything after submitFrame returns is submitted work and never aborts.
const submitBody = `    private submitDrawEncoder(encoder: GPUCommandEncoder): void {
        const commandBuffer = finishFrameEncoder(encoder);
        // Keep the spent wrapper reachable: V8 otherwise clears its weak method feedback and
        // recompiles this boundary after GC.
        this._lastSubmittedEncoder = encoder;
        this._commandBuffers[0] = commandBuffer;
        submitFrame(this.gpu.device.queue, this._commandBuffers);
`;
const patchedSubmitBody = `    private submitDrawEncoder(encoder: GPUCommandEncoder, drawGroup = false): void {
        try {
            const commandBuffer = finishFrameEncoder(encoder);
            // Keep the spent wrapper reachable: V8 otherwise clears its weak method feedback and
            // recompiles this boundary after GC.
            this._lastSubmittedEncoder = encoder;
            this._commandBuffers[0] = commandBuffer;
            submitFrame(this.gpu.device.queue, this._commandBuffers);
        } catch (error) {
            // Not submitted: abort this exact draw encoder; the original error owns the failure.
            if (drawGroup) {
                this._frameEncoder = encoder;
                try { this.abortDrawGroup(); } catch { /* preserve the submission error */ }
            }
            throw error;
        }
`;
const endSubmit = "        if (encoder && !this._disposed) this.submitDrawEncoder(encoder);\n        else this.releaseRetiredResources();";
const patchedEndSubmit = "        if (encoder && !this._disposed) this.submitDrawEncoder(encoder, true);\n        else this.releaseRetiredResources();";

/** The unsubmitted-frame rollback, also applied once to a source marked before it existed. */
function transformSubmitSource(source) {
    source = once(source, submitBody, patchedSubmitBody, "unsubmitted draw encoder rollback");
    return once(source, endSubmit, patchedEndSubmit, "draw-group submission");
}

/**
 * Apply the engine seam to one clean 0.10.5 world source. A marked source is
 * accepted only when its complete replacement is still present, so rerunning
 * setup is a no-op while a partial/manual edit fails closed.
 */
export function transformWorldSource(source) {
    // The repository-owned unified patch is also a supported recovery path.
    // It cannot carry the transform marker until it has been seen by this
    // driver, so recognize its complete body and canonicalize it instead of
    // inserting a second callback set on the next setup run.
    if (!source.includes(WORLD_ABORT_MARKER) && source.includes("private readonly _frameAbortCallbacks")) {
        const body = source.replace(/\n+$/, "");
        return transformWorldSource(`${body}\n\n${WORLD_ABORT_MARKER}\n`);
    }
    if (source.includes(WORLD_ABORT_MARKER)) {
        const required = [
            abortFields,
            abortRegistration.trimStart(),
            abortMethods.trimStart(),
            "this.resetFrameAbortCallbacks();",
            "this.runFrameAbortCallbacks(encoder);",
        ];
        for (const text of required) {
            if (!source.includes(text)) {
                throw new Error(`MAIN frame-abort marked world is incomplete near ${text.slice(0, 48)}`);
            }
        }
        // A world marked before the unsubmitted-frame rollback gains it once.
        if (!source.includes(patchedSubmitBody) && !source.includes(patchedEndSubmit)) return transformSubmitSource(source);
        if (!source.includes(patchedSubmitBody) || !source.includes(patchedEndSubmit)) {
            throw new Error("MAIN frame-abort marked world has a partial unsubmitted-frame rollback");
        }
        return source;
    }

    source = once(
        source,
        "    private _frameSubmitCallbackCount = 0;\n",
        `    private _frameSubmitCallbackCount = 0;\n${abortFields}\n`,
        "callback fields",
    );

    const submitMethod = `    onFrameSubmit(callback: () => void): void {
        if (!this._inDrawGroup)
            throw new Error(
                "World.onFrameSubmit is available only during the draw group of step()",
            );
        if (this._disposed) throw new Error("World.onFrameSubmit: world is disposed");
        const index = this._frameSubmitCallbackCount++;
        if (index === this._frameSubmitCallbacks.length) this._frameSubmitCallbacks.push(callback);
        else this._frameSubmitCallbacks[index] = callback;
    }
`;
    source = once(source, submitMethod, `${submitMethod}${abortRegistration}`, "registration method");

    source = once(
        source,
        "    private beginDrawGroup(): void {\n        this.resetFrameSubmitCallbacks();\n        this._inDrawGroup = true;\n    }",
        `    private beginDrawGroup(): void {
        this.resetFrameSubmitCallbacks();
        this.resetFrameAbortCallbacks();
        this._inDrawGroup = true;
    }`,
        "draw-group reset",
    );

    const submitReset = `    private resetFrameSubmitCallbacks(): void {
        for (let i = 0; i < this._frameSubmitCallbackCount; i++)
            this._frameSubmitCallbacks[i] = undefined;
        this._frameSubmitCallbackCount = 0;
    }
`;
    source = once(source, submitReset, `${submitReset}${abortMethods}`, "callback reset methods");

    const abortBody = `    private abortDrawGroup(): void {
        this._inDrawGroup = false;
        this._frameEncoder = undefined;
        this.resetFrameSubmitCallbacks();
        if (this._frameCopyCount > 0 && !this._disposed) {`;
    const patchedAbortBody = `    private abortDrawGroup(): void {
        const encoder = this._frameEncoder;
        this._inDrawGroup = false;
        this._frameEncoder = undefined;
        this.resetFrameSubmitCallbacks();
        this.runFrameAbortCallbacks(encoder);
        if (this._frameCopyCount > 0 && !this._disposed) {`;
    source = once(source, abortBody, patchedAbortBody, "discard callback dispatch");

    const disposeReset = `        this._frameSubmitCallbacks.length = 0;
        this._frameSubmitCallbackCount = 0;
        this._commandBuffers.length = 0;`;
    const patchedDisposeReset = `        this._frameSubmitCallbacks.length = 0;
        this._frameSubmitCallbackCount = 0;
        this._frameAbortCallbacks.length = 0;
        this._frameAbortCallbackCount = 0;
        this._commandBuffers.length = 0;`;
    source = once(source, disposeReset, patchedDisposeReset, "dispose reset");
    source = transformSubmitSource(source);

    return `${source}\n${WORLD_ABORT_MARKER}\n`;
}

/** Apply the same transform used by both root and isolated example setup. */
export async function applyWorldAbortPatch(engine) {
    const packagePath = resolve(engine, "package.json");
    const version = JSON.parse(await readFile(packagePath, "utf8")).version;
    if (version !== WORLD_ABORT_VERSION) {
        throw new Error(
            `MAIN frame-abort patch requires Shallot ${WORLD_ABORT_VERSION}, received ${version}`,
        );
    }
    const worldPath = resolve(engine, WORLD_ABORT_TARGET);
    const before = await readFile(worldPath, "utf8");
    const after = transformWorldSource(before);
    if (after !== before) await writeFile(worldPath, after);
    return { world: after, changed: after !== before };
}
