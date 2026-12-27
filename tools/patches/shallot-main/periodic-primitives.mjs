import { append, engine } from './engine-source.mjs';

const edits = [
  [5, 'const phi = u * Math.PI * 2;', 'const [cosPhi, sinPhi] = periodicCircleSample(u);'],
  [1, 'const theta = v * Math.PI;', 'const [cosTheta, sinTheta] = periodicCircleSample(v * 0.5);'],
  [0, 'const theta = (y / halfRings) * (Math.PI / 2);', 'const [cosTheta, sinTheta] = periodicCircleSample((y / halfRings) * 0.25);'],
  [0, 'Math.sin(theta) * Math.cos(phi)', 'sinTheta * cosPhi'],
  [0, 'Math.sin(theta) * Math.sin(phi)', 'sinTheta * sinPhi'],
  [0, 'Math.cos(theta)', 'cosTheta'],
  [0, 'Math.cos(phi)', 'cosPhi'],
  [0, 'Math.sin(phi)', 'sinPhi'],
];
/** Round primitives meet themselves exactly. Roundoff at a full turn put the
 * two copies of a seam on opposite sides of a quantization step, which drew a
 * line down the seam. */
export function primitives(source) {
  for (const [count, from, to] of edits) {
    const found = source.split(from).length - 1;
    if (!found || (count && found !== count)) throw Error('Unsupported package source: round primitives');
    source = source.replaceAll(from, to);
  }
  if (/\b(?:theta|phi)\b/.test(source)) throw Error('Unsupported package source: round primitives');
  return append(source, `function periodicCircleSample(turn: number): [number, number] {
    if (turn === 0 || turn === 1) return [1, 0];
    if (turn === 0.25) return [0, 1];
    if (turn === 0.5) return [-1, 0];
    if (turn === 0.75) return [0, -1];
    return [Math.cos(turn * Math.PI * 2), Math.sin(turn * Math.PI * 2)];
}`);
}
export const periodicPrimitives = { files: { [engine + 'core/mesh/primitives.ts']: primitives } };
