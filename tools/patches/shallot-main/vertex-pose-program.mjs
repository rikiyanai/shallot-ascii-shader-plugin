// A material's vertex stage as an ordinary callable function. TypeGPU generates
// it from the typed function; nothing here reads or rewrites resolved WGSL.
import { after, gpu, once } from './engine-source.mjs';

const symbol = 'shallot.material.vertex-pose-program';
export function vertexPoseCoreSource(source) {
  source = once(source, 'createFnCore(implementation, functionType, workgroupSize)', 'createFnCore(implementation, defaultFunctionType, workgroupSize)', 'function core');
  source = once(source, 'resolve(ctx, argTypes, returnType, entryInput) {', 'resolve(ctx, argTypes, returnType, entryInput, functionType = defaultFunctionType) {', 'function core resolve');
  source = once(source, '${getAttributesString(a.type)}${argName}:', "${functionType === 'vertex-helper' ? '' : getAttributesString(a.type)}${argName}:", 'function arguments');
  return once(source, 'if (isArgUsedInBody(argName, replacedImpl)) {', "if (functionType === 'vertex-helper' || isArgUsedInBody(argName, replacedImpl)) {", 'used arguments');
}
export function vertexPoseGeneratorSource(source) {
  source = once(source, ".filter((arg) => arg.used || options.functionType === 'normal')", ".filter((arg) => arg.used || options.functionType === 'normal' || options.functionType === 'vertex-helper')", 'generated arguments');
  return once(source, '${getAttributesString(arg.decoratedType)}${arg.name}:', "${options.functionType === 'vertex-helper' ? '' : getAttributesString(arg.decoratedType)}${arg.name}:", 'generated attributes');
}
export function vertexPoseFunctionSource(source) {
  const schema = 'import { undecorate } from "../../data/dataTypes.js";';
  if (!source.includes(schema)) source = schema + '\n' + source;
  // How this TypeGPU enters the vertex stage; 0.12.8 and 0.12.12 differ.
  const stage = ["ctx.withShaderStage('vertex', ", "ctx.withSlots([[shaderStageSlot, 'vertex']], "].find(way => source.includes(way + '() => core.resolve('));
  if (!stage) throw Error('Unsupported package source: vertex stage');
  return after(source, '    const result = {\n        shell,', `
        [Symbol.for('${symbol}')]() {
            // Only the engine's own vertex contract is callable: it states every
            // input and output by type, so no vertex-buffer layout is guessed.
            const keys = Object.keys(shell.in ?? {});
            const builtin = (schema, name) => schema?.attribs?.some(a => a.type === '@builtin' && a.params[0] === name);
            if (entryInput.dataSchema || keys.length !== 2 || keys[0] !== 'vidx' || keys[1] !== 'iid'
                || !builtin(shell.in.vidx, 'vertex_index') || !builtin(shell.in.iid, 'instance_index')) {
                throw new Error('A callable vertex function needs the vidx and iid inputs');
            }
            if (!('world' in shell.out) || !('worldNormal' in shell.out)) {
                throw new Error('A callable vertex function needs the world and worldNormal outputs');
            }
            const hasOutput = (key, type) => key in shell.out && undecorate(shell.out[key]).type === type;
            const manifest = { entry: '', position: Object.keys(shell.out).find(key => builtin(shell.out[key], 'position')), entity: hasOutput('eid', 'u32'), row: hasOutput('row', 'u32'), uv: hasOutput('uv', 'vec2f') };
            const shader = {
                [$internal]: true,
                [$resolve](ctx) {
                    const output = createIoSchema(shell.out, ctx.varyingLocations).$name('MainPose_Output');
                    if (typeof implementation === 'string') core.setExternals('out', { Out: output });
                    const resolved = ${stage}() => core.resolve(ctx, [], output, entryInput, 'vertex-helper'));
                    manifest.entry = resolved.value;
                    return resolved;
                },
            };
            return { shader, manifest };
        },`, 'vertex function');
}
export const vertexPoseProgram = { files: {
  [gpu + 'core/function/fnCore.js']: vertexPoseCoreSource,
  [gpu + 'tgsl/wgslGenerator.js']: vertexPoseGeneratorSource,
  [gpu + 'core/function/tgpuVertexFn.js']: vertexPoseFunctionSource,
} };
