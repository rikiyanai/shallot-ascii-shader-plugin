// A material's own program, drawn for entities that the engine's draw list
// skips. engine/material-receivers.ts joins forward.ts, whose private resource
// resolution it shares; vertex-pose-program.mjs makes the vertex function callable.
import { readFileSync } from 'node:fs';
import { append, engine, once } from './engine-source.mjs';

const rendering = engine + 'standard/rendering/';
const own = name => readFileSync(new URL('engine/' + name + '.ts', import.meta.url), 'utf8').replaceAll('\r\n', '\n');

const geometryStage = `const geometryStages = { create: () => new WeakMap<CompiledMaterial, { vertexProgram: { code: string; entry: string; position?: string }; layouts: GPUBindGroupLayout[] }>() };
/** The vertex function of one compiled material as callable WGSL, resolved with
 * the same slot values as its color program. */
export function materialGeometryStage(world: World, compiled: CompiledMaterial) {
    const stages = world.resource(geometryStages);
    const cached = stages.get(compiled);
    if (cached) return cached;
    const surface = compiled.owner;
    const factory = (compiled.args.vertex as unknown as Record<PropertyKey, unknown>)[Symbol.for('shallot.material.vertex-pose-program')];
    if (typeof factory !== 'function') throw new Error('The installed typegpu has no vertex-pose program. Run shallot-ascii install.');
    const pose = factory.call(compiled.args.vertex);
    const resolved = tgpu.resolveWithContext([pose.shader], {
        config: (cfg) => {
            let configured = instanceDataRoot(world, cfg.with(indirectLightSlot, indirectLightSources(world)), surface.layout, surface.instanceData, meshInstanceTable(world));
            for (const [accessor, value] of surface.slots ?? []) configured = configured.with(accessor, value);
            if (surface.readsPrepass?.depth) configured = configured.with(prepassDepthSlot, prepassDepthRead);
            if (surface.readsPrepass?.normal) configured = configured.with(prepassNormalSlot, prepassNormalRead);
            return configured;
        },
    });
    if (resolved.catchall || resolved.usedImmediate || resolved.logResources)
        throw new Error(\`Material \${surface.name}: a vertex function drawn as text cannot use implicit bindings or shader logging\`);
    const stage = {
        vertexProgram: Object.freeze({ code: resolved.code, ...pose.manifest }),
        layouts: [engineLayout, shadowLayout, surface.layout].map((layout) => world.gpu.root.unwrap(layout)),
    };
    stages.set(compiled, stage);
    return stage;
}`;
const imports = `import { Frame, RenderContext, ViewUniforms } from "../../core/rendering";
import { precompile, precompileScope } from "../../engine";
import { LightCull } from "./cluster";
import { uploadInstanceData } from "./instance-data";
import { viewLighting } from "./lighting";
import { alphaPipelineKey, AlphaPipelineKey, CullModeCode } from "./material-type";
import { materialGeometryStage } from "./pipelines";
import { ReceiverBatches, type ReceiverGroup, type ReceiverRun } from "./receiver-batches";
import { ssaoTexture } from "./ssao";
`;
export const materialReceivers = {
  adds: { [rendering + 'receiver-batches.ts']: own('receiver-batches') },
  files: {
    [rendering + 'pipelines.ts']: source => append(source, geometryStage),
    // The same slots configure a program's root and a shader resolved on its own.
    [rendering + 'instance-data.ts']: source => once(source,
      'export function instanceDataRoot(\n    world: World,\n    root: ReturnType<World["gpu"]["root"]["with"]>,',
      'export function instanceDataRoot<T extends { with(slot: any, value: any): T }>(\n    world: World,\n    root: T,', 'instance data slots'),
    [rendering + 'forward.ts']: source => append(joined(source), own('material-receivers')),
    [rendering + 'index.ts']: source => append(source, `export {
    drawMaterialReceivers,
    type MaterialReceiver,
    type MaterialReceiverDraw,
    materialReceiverWork,
    POSED_BY_CALLER,
    prepareMaterialReceivers,
} from "./forward";`),
  },
};
/** Add the names the receivers need and forward.ts does not import yet. */
function joined(source) {
  const known = new Set([...source.matchAll(/^import (?:type )?\{([^}]*)\} from/gm)].flatMap(match =>
    match[1].split(',').map(name => name.trim().replace(/^type /, '')).filter(Boolean)));
  const lines = imports.trim().split('\n').flatMap(line => {
    const [, names, from] = /^import \{ (.*) \} from "(.*)";$/.exec(line);
    const missing = names.split(', ').filter(name => !known.has(name.replace(/^type /, '')));
    return missing.length ? [`import { ${missing.join(', ')} } from "${from}";`] : [];
  });
  return lines.join('\n') + '\n' + source;
}
