// The camera's display transform for paint that MAIN sampled itself. The
// grading record gets one writer, shared with the engine's own pass.
import { readFileSync } from 'node:fs';
import { after, append, engine, once } from './engine-source.mjs';

export function transformPaintGrading(source) {
  const first = '            const hasGrade = world.has(eid, ColorGrading);\n', last = '            state.words[29] = view.sortedIndexForTarget ? 1 : 0;\n';
  const from = source.indexOf(first), to = source.indexOf(last, from);
  if (from < 0 || to < 0) throw Error('Unsupported package source: grading record');
  const body = source.slice(from, to);
  source = once(source, body + last, '            writeGrading(world, eid, state, !!view.sortedIndexForTarget);\n', 'grading record');
  const columns = ['        const grading = world.storage(ColorGrading);\n', '        const methods = world.storage(Tonemapping);\n', '        const dither = world.storage(DebandDither);\n'];
  for (const line of columns) source = once(source, line, '', 'grading columns');
  return after(source, 'const SECTION_FIELDS = ["saturation", "contrast", "gamma", "gain", "lift"] as const;\n', `/** Fill the shared staging record with one camera's grading. */
export function writeGrading(world: World, eid: number, state: { bytes: Float32Array; words: Uint32Array }, premultiplied: boolean): void {
${columns.join('').replace(/^ {8}/gm, '    ')}    const b = state.bytes;
${body.replace(/^ {8}/gm, '')}    state.words[29] = premultiplied ? 1 : 0;
}
`, 'grading fields');
}
export const paintDisplay = {
  adds: { [engine + 'core/rendering/paint-display.ts']: readFileSync(new URL('engine/paint-display.ts', import.meta.url), 'utf8').replaceAll('\r\n', '\n') },
  files: {
    [engine + 'core/rendering/tonemapping-state.ts']: transformPaintGrading,
    [engine + 'core/rendering/index.ts']: source => append(source, 'export { compilePaintDisplay, type PaintDisplay } from "./paint-display";'),
  },
};
