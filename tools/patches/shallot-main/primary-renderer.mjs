// A renderer that draws canvas views itself, and the engine work it makes idle.
import { readFileSync } from 'node:fs';
import { after, append, before, engine, once } from './engine-source.mjs';

const rendering = engine + 'core/rendering/', standard = engine + 'standard/rendering/';
const own = name => readFileSync(new URL('engine/' + name + '.ts', import.meta.url), 'utf8').replaceAll('\r\n', '\n');

const importing = (names, from) => source => `import { ${names} } from "${from}";\n` + source;
export function phases(source) {
  const from = source.indexOf('function recordMainPass(');
  if (from < 0) throw Error('Unsupported package source: main pass');
  // The prepared scene is complete here; sorting and drawing it are the engine's own.
  const pass = after(source.slice(from), '    if (!view.framebuffer) return;', `
    if (primaryOwnsView(this, view)) {
        this.resource(PrimaryRenderer).draw!(this, view, eid);
        return;
    }`, 'main pass entry');
  return importing('PrimaryRenderer, primaryOwnsView', './primary-renderer')(source.slice(0, from) + pass);
}
/** The primary renderer clears and covers its target, so the camera's effect
 * chain and the outlines drawn before it would never show. */
export const tonemapping = source => importing('primaryOwnsView', './primary-renderer')(once(source,
  '            if (!view?.present || !view.framebuffer || world.has(eid, CustomPresentation)) continue;',
  '            if (!view?.present || !view.framebuffer || world.has(eid, CustomPresentation) || primaryOwnsView(world, view)) continue;',
  'tonemapping camera loop'));
export const outline = source => importing('primaryOwnsView', '../../core/rendering/primary-renderer')(once(source,
  '            const view = world.resource(Views).get(camEid);\n            if (!view?.framebuffer) continue;\n            const cameraMask',
  '            const view = world.resource(Views).get(camEid);\n            if (!view?.framebuffer || primaryOwnsView(world, view)) continue;\n            const cameraMask',
  'outline camera loop'));
/** Draw lists and shadow maps have no reader while the primary renderer owns every view. */
export const idle = (...systems) => source => {
  for (const system of systems) {
    const from = source.indexOf('const ' + system + ': System = {'), hook = 'update(world) {', update = source.indexOf(hook, from);
    if (from < 0 || update < 0 || source.slice(from, update).includes('\n};')) throw Error('Unsupported package source: ' + system);
    source = source.slice(0, update + hook.length) + '\n        if (primaryOwnsFrame(world)) return;' + source.slice(update + hook.length);
  }
  return importing('primaryOwnsFrame', '../../core/rendering/primary-renderer')(source);
};
/** Color programs are not compiled when every camera draws to a canvas that the
 * primary renderer owns. That renderer is set up while this function already
 * runs, so the question is asked for each program. */
export function warm(source) {
  source = after(source, '    const pipelines = new Map<TgpuRenderPipeline<any>, string>();\n',
    '    const color = new Set<TgpuRenderPipeline<any> | undefined>();\n', 'material programs');
  source = before(source, '                for (const p of [\n                    compiled.color,\n',
    '                for (const p of [compiled.color, compiled.transparent, compiled.single?.color, compiled.single?.transparent, compiled.stacked]) if (p) color.add(p);\n', 'material color programs');
  source = after(source, '        pipelines.set(cb.single, bg.name);\n', '        color.add(cb.color).add(cb.single);\n', 'background programs');
  source = once(source, 'pending = pipeline.initAsync();',
    'pending = color.has(pipeline) && !engineDrawsColor(world) ? Promise.resolve() : pipeline.initAsync();', 'program compile');
  return importing('engineDrawsColor', '../../core/rendering/primary-renderer')(source);
}
export const primaryRenderer = {
  adds: { [rendering + 'primary-renderer.ts']: own('primary-renderer') },
  files: {
    [rendering + 'phases.ts']: phases,
    [rendering + 'tonemapping-state.ts']: tonemapping,
    [engine + 'extras/outline/index.ts']: outline,
    [standard + 'forward.ts']: idle('ShadowCameraSystem', 'ShadowMapSystem', 'ResolveDrawsSystem'),
    [standard + 'preprocess.ts']: idle('MeshPreprocessSystem'),
    [standard + 'pipelines.ts']: warm,
    // The cameras and matrices of the frame being drawn.
    [rendering + 'index.ts']: source => append(source,
      'export { PrimaryRenderer } from "./primary-renderer";\nexport { renderFrameKey } from "./frame-state";'),
  },
};
