/** The marks of the font: their numbers, footprints and widths, in the order of
 * the table that the shaders read. */
import bank from './native-glyphs.json';
import { wordCapacity, writeWords } from './contour-words.js';
import { rowTransitions } from './native-row-layout.js';
export const glyphs = bank.glyphs;
export const indices = new Map(glyphs.map((g, i) => [g.text, i]));
export const fontHash = bank.fontSha256;
export const rowTransitionOffset = glyphs.length * 20 + 128 + wordCapacity;
export const chordOffset = rowTransitionOffset + rowTransitions.length;
export const runOffset = chordOffset + 60;
export function masks() {
    const data = new Uint32Array(runOffset + 2 * 8 * 8 * 2);
    glyphs.forEach((g, i) => {
        data[i * 20] = g.advance;
        // Index the nonempty rows of the same font masks read by ink().
        for (const [x, y] of g.points) {
            data[i * 20 + 1 + y] |= 1 << (x + 8);
            data[i * 20 + 18] |= 1 << y;
        }
    });
    const wide = '\u2500\uff3f\uffe3\u2502\uff0f\uff3c\u250c\u2510\u2514\u2518\u251c\u2524\u2227\u2229\u222a\u30ce';
    const narrow = "|/()l!'.,:_-i" + '\uff08\uff09\uff89';
    const table = data.subarray(glyphs.length * 20);
    for (const [i, ch] of [...wide, ...narrow].entries()) {
        const index = indices.get(ch);
        const g = glyphs[index];
        if (!g)
            throw Error('Unavailable stroke ' + ch);
        const dx = Math.max(0, Math.floor(((i < 16 ? 16 : 8) - g.advance) / 2));
        table[i * 4 + 2] = index;
        table[i * 4 + 3] = dx;
        for (const [x, y] of g.points) {
            const cx = (x + dx) >> 1, cy = Math.min(y >> 1, 7);
            if (cx >= 0 && cx < (i < 16 ? 8 : 4))
                table[i * 4 + (cy >> 2)] |= 1 << ((cy % 4) * 8 + cx);
        }
    }
    writeWords(data, indices);
    data.set(rowTransitions, rowTransitionOffset);
    data.set(chordMasks, chordOffset);
    // Same eight samples as traced(), with one bin of transverse tolerance.
    // Compile once for both axes. The GPU reads just the winning chord.
    for (let axis = 0; axis < 2; axis++)
        for (let a = 0; a < 8; a++)
            for (let b = 0; b < 8; b++) {
                const start = runOffset + 2 * (axis * 64 + a * 8 + b);
                for (let k = 0; k < 8; k++) {
                    const at = Math.floor((a * (7 - k) + b * k + 3) / 7);
                    for (let side = Math.max(0, at - 1); side <= Math.min(7, at + 1); side++) {
                        const bit = axis ? k * 8 + side : side * 8 + k;
                        data[start + (bit >> 5)] |= 1 << (bit % 32);
                    }
                }
            }
    return data;
}
export const id = (s) => { const i = indices.get(s); if (i === undefined)
    throw Error('Missing font character ' + s); return i + 'u'; };
// Rasterize before reducing to 2px bins. Translating a reduced mask by
// an odd number of pixels loses the phase of the actual font strokes.
const chordMasks = ['／', '＼'].flatMap(ch => Array.from({ length: 15 }, (_, k) => {
    const mask = [0, 0];
    for (const [x, y] of glyphs[indices.get(ch)].points) {
        const col = (x + k - 7) >> 1, row = Math.min(7, y >> 1);
        if (col >= 0 && col < 8)
            mask[row >> 2] = mask[row >> 2] | 1 << ((row % 4) * 8 + col);
    }
    return mask;
})).flat();
