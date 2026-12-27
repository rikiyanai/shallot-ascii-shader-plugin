const wordsPerVertex = 8, deltaWidth = 4;
function bind(source) {
    const d = source.deformation, words = new Uint32Array(d.buffer, d.byteOffset, d.byteLength / 4), floats = new Float32Array(d.buffer, d.byteOffset, d.byteLength / 4);
    const n = words.length / wordsPerVertex, joints = new Uint32Array(n * 4), weights = new Float32Array(n * 4);
    let count = 0;
    for (let v = 0; v < n; v++)
        for (let k = 0; k < 4; k++) {
            const joint = words[v * wordsPerVertex + (k >> 1)] >>> (k & 1 ? 16 : 0) & 0xffff, weight = floats[v * wordsPerVertex + 4 + k];
            joints[v * 4 + k] = joint;
            weights[v * 4 + k] = weight;
            if (weight > 0)
                count = Math.max(count, joint + 1);
        }
    const bindPalette = new Float32Array(count * 16);
    for (let i = 0; i < count * 16; i += 16)
        bindPalette[i] = bindPalette[i + 5] = bindPalette[i + 10] = bindPalette[i + 15] = 1;
    return { joints, weights, bindPalette, count, skinned: count > 0 };
}
/** One view's posed glTF sources. Morphs move the vertices, then joints, then the entity's own transform. */
export class Deformations {
    bindings = new WeakMap();
    morphs = new Map();
    /** Once a frame. The engine clears an entity's row when it leaves the world, and its copy goes with it. */
    prune(rows) { for (const eid of this.morphs.keys())
        if (!rows?.offsets[eid * 4 + 1])
            this.morphs.delete(eid); }
    pose(eid, source, rows) {
        if (!source.deformation || !rows)
            return;
        const at = eid * 4, joint = rows.offsets[at] ?? 0, weight = rows.offsets[at + 1] ?? 0, targets = rows.offsets[at + 2] ?? 0;
        const moved = weight ? this.morph(eid, source, rows, weight - 1, targets) : undefined;
        let binding = this.bindings.get(source.deformation);
        if (!binding)
            this.bindings.set(source.deformation, binding = bind(source));
        const { joints, weights, bindPalette, count, skinned } = binding;
        // An entity without joints keeps its bind pose, as the engine draws it.
        const palette = joint ? rows.joints.subarray((joint - 1) * 16, (joint - 1 + count) * 16) : bindPalette;
        const weightedSkin = skinned ? { partCount: count, influences: 4, joints, weights, palette, bindPalette } : undefined;
        return { ...moved, ...(weightedSkin ? { weightedSkin } : {}) };
    }
    morph(eid, source, rows, first, count) {
        let m = this.morphs.get(eid);
        if (m?.source !== source || m.weights.length !== count) {
            m = { source, positions: source.positions.slice(), weights: new Float32Array(count), revision: source.revision };
            this.morphs.set(eid, m);
        }
        let same = true;
        for (let t = 0; t < count; t++) {
            const w = rows.weights[first + t];
            if (m.weights[t] !== w) {
                m.weights[t] = w;
                same = false;
            }
        }
        if (!same) {
            const d = source.deformation, words = new Uint32Array(d.buffer, d.byteOffset, d.byteLength / 4);
            m.positions.set(source.positions);
            for (let v = 0; v < m.positions.length / 3; v++) {
                const texel = words[v * wordsPerVertex + 2], descriptor = words[v * wordsPerVertex + 3], mask = descriptor & 7;
                if (!(mask & 1))
                    continue;
                const stride = (mask & 1) + (mask >> 1 & 1) + (mask >> 2 & 1), targets = Math.min(descriptor >>> 3, count);
                for (let t = 0; t < targets; t++) {
                    const w = m.weights[t];
                    if (!w)
                        continue;
                    const from = (texel + t * stride) * deltaWidth;
                    for (let a = 0; a < 3; a++)
                        m.positions[v * 3 + a] += w * rows.deltas[from + a];
                }
            }
            m.revision++;
        }
        return { positions: m.positions, revision: m.revision, morphed: true };
    }
}
