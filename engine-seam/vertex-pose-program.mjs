import {readFile,writeFile} from 'node:fs/promises';
import {resolve,dirname} from 'node:path';
import {createRequire} from 'node:module';

// A1: ask the pinned producer to generate an ordinary callable pose function.
// Never recover one by rewriting its resolved @vertex WGSL declaration.
export const VERTEX_POSE_PROGRAM='shallot.material.vertex-pose-program';
const MARK='/* SHALLOT_VERTEX_POSE_PROGRAM_0128 */';
function once(source,before,after){
 if(source.split(before).length!==2)throw Error('TypeGPU 0.12.8 vertex-pose anchor changed: '+before.slice(0,90));
 return source.replace(before,after);
}
export function vertexPoseCoreSource(source){
 const positional='if (isArgUsedInBody(argName, replacedImpl)) {';
 const helperPositional="if (functionType === 'vertex-helper' || isArgUsedInBody(argName, replacedImpl)) {";
 if(source.includes(MARK))return source.includes(helperPositional)?source:once(source,positional,helperPositional);
 source=once(source,'createFnCore(implementation, functionType, workgroupSize)', 'createFnCore(implementation, defaultFunctionType, workgroupSize)');
 source=once(source,'resolve(ctx, argTypes, returnType, entryInput) {', 'resolve(ctx, argTypes, returnType, entryInput, functionType = defaultFunctionType) {');
 source=once(source,'${getAttributesString(a.type)}${argName}:', '${functionType === \'vertex-helper\' ? \'\' : getAttributesString(a.type)}${argName}:');
 source=once(source,positional,helperPositional);
 return source+'\n'+MARK+'\n';
}
export function vertexPoseGeneratorSource(source){
 if(source.includes(MARK))return source;
 source=once(source,".filter((arg) => arg.used || options.functionType === 'normal')", ".filter((arg) => arg.used || options.functionType === 'normal' || options.functionType === 'vertex-helper')");
 source=once(source,'${getAttributesString(arg.decoratedType)}${arg.name}:', '${options.functionType === \'vertex-helper\' ? \'\' : getAttributesString(arg.decoratedType)}${arg.name}:');
 return source+'\n'+MARK+'\n';
}
export function vertexPoseFunctionSource(source){
 if(source.includes(MARK)){
  // Replace only this patch's owned property on refresh. Keep every other
  // native method/import and any independent producer patch unchanged.
  const start=source.indexOf(`        [Symbol.for('${VERTEX_POSE_PROGRAM}')]() {`),end=source.indexOf('\n        $uses(',start);
  if(start<0||end<0)throw Error('TypeGPU vertex-pose owned property changed');
  source=source.slice(0,start)+source.slice(end+1);
  source=source.replace('\n'+MARK+'\n','');
 }
 const schemaImport='import { undecorate } from "../../data/dataTypes.js";';
 if(!source.includes(schemaImport))source=schemaImport+'\n'+source;
 source=once(source,'    const result = {\n        shell,',`    const result = {
        shell,
        [Symbol.for('${VERTEX_POSE_PROGRAM}')]() {
            // This adapter owns a positional invocation, not a vertex-buffer
            // layout guess. Input/output facts come from the typed shell.
            const keys = Object.keys(shell.in ?? {});
            const builtin = (schema, name) => schema?.attribs?.some(a => a.type === '@builtin' && a.params[0] === name);
            if (entryInput.dataSchema || keys.length !== 2 || keys[0] !== 'vidx' || keys[1] !== 'iid'
                || !builtin(shell.in.vidx, 'vertex_index') || !builtin(shell.in.iid, 'instance_index')) {
                throw new Error('MAIN pose requires the native vidx/iid input contract');
            }
            if (!('world' in shell.out) || !('worldNormal' in shell.out)) {
                throw new Error('MAIN pose requires native world/worldNormal output');
            }
            const hasOutput = (key, type) => key in shell.out && undecorate(shell.out[key]).type === type;
            const manifest = { entry: '', position: Object.keys(shell.out).find(key => builtin(shell.out[key], 'position')), entity: hasOutput('eid', 'u32'), row: hasOutput('row', 'u32'), uv: hasOutput('uv', 'vec2f') };
            const shader = {
                [$internal]: true,
                [$resolve](ctx) {
                    const output = createIoSchema(shell.out, ctx.varyingLocations).$name('MainPose_Output');
                    if (typeof implementation === 'string') core.setExternals('out', { Out: output });
                    const resolved = ctx.withSlots([[shaderStageSlot, 'vertex']], () => core.resolve(ctx, [], output, entryInput, 'vertex-helper'));
                    manifest.entry = resolved.value;
                    return resolved;
                },
            };
            return { shader, manifest };
        },`);
 return source+'\n'+MARK+'\n';
}
export async function applyVertexPoseProgram(engine){
 const require=createRequire(resolve(engine,'package.json')),root=dirname(require.resolve('typegpu/package.json'));
 const version=JSON.parse(await readFile(resolve(root,'package.json'),'utf8')).version;
 if(version!=='0.12.8')throw Error('MAIN vertex pose requires TypeGPU 0.12.8, received '+version);
 // Prepare every transformed source before any write, so an upstream anchor
 // mismatch cannot install a half-generated function/generator contract.
 const changes=[];
 for(const [name,transform] of [['core/function/fnCore.js',vertexPoseCoreSource],['tgsl/wgslGenerator.js',vertexPoseGeneratorSource],['core/function/tgpuVertexFn.js',vertexPoseFunctionSource]]){
  const path=resolve(root,name),before=await readFile(path,'utf8');changes.push({path,before,after:transform(before)});
 }
 for(const {path,before,after} of changes)if(after!==before)await writeFile(path,after);
}
