// Bit 3 nominates a rigid rim. Only the visible projection can confirm it.
// Classification runs on mesh upload and reuses the culling bounds.
export const radialFlag = 8;
export function hasCircularRim(p, indices, box) {
    if (indices.length < 30 || indices.length > 120000)
        return false;
    const size = (k) => box[k + 4] - box[k];
    let axis = size(0) < size(1) ? 0 : 1;
    if (size(2) < size(axis))
        axis = 2;
    const u = (axis + 1) % 3, v = (axis + 2) % 3;
    const diameter = Math.max(size(u), size(v));
    if (!(diameter > 0 && size(axis) < diameter * 0.35 && Math.min(size(u), size(v)) > diameter * 0.96))
        return false;
    const x = (box[u] + box[u + 4]) / 2, y = (box[v] + box[v + 4]) / 2;
    // Require a continuous outer profile. Checking triangle edges also rejects
    // inscribed boxes and disconnected spokes whose tips lie on a circle.
    const scale = 2 / diameter;
    let sectors = 0;
    for (let i = 0; i < indices.length; i++) {
        const j = indices[i] * 3;
        const a = (p[j + u] - x) * scale, b = (p[j + v] - y) * scale;
        const r = a * a + b * b;
        if (!(r <= 1.08))
            return false;
        if (r < 0.91)
            continue;
        const k = indices[i % 3 === 2 ? i - 2 : i + 1] * 3;
        const c = (p[k + u] - x) * scale, d = (p[k + v] - y) * scale;
        if (c * c + d * d < 0.91 || a * c + b * d < 0.86 || Math.abs(a * d - b * c) < 0.001)
            continue;
        sectors |= 1 << (Math.floor(Math.atan2(b + d, a + c) * 8 / Math.PI) & 15);
    }
    return sectors === 0xffff;
}
// Bit 7 is independent of the open circular rim, absorption and clearance.
// Only a rigid closed round can be a member of a shared projected crown.
export const closedRoundFlag = 128;
/** Set beside closedRoundFlag where the round is glass: what stands behind it
 * is drawn between its two sides. */
export const clearRoundFlag = 256;
/** Source text of the test for a closed round. A box carries the same bit
 * beside its own. */
export const closedRoundTest = (traits) => `(${traits}&${closedRoundFlag | 15}u)==${closedRoundFlag}u`;
export function closedRound(p, ids, b) {
    const d = b[4] - b[0], r = d / 2, rr = r * r;
    if (!(r > 0) || ids.length < 12 || ids.length % 3 || Math.abs(b[5] - b[1] - d) > d * 1e-5 || Math.abs(b[6] - b[2] - d) > d * 1e-5)
        return false;
    const cx = b[0] + r, cy = b[1] + r, cz = b[2] + r;
    // Reject non-round meshes before allocating topology scratch.
    for (let i = 0; i < p.length; i += 3) {
        const x = p[i] - cx, y = p[i + 1] - cy, z = p[i + 2] - cz;
        if (!(Math.abs(x * x + y * y + z * z - rr) <= rr * 1e-4))
            return false;
    }
    // Weld only exact geometric duplicates (seams and poles). Every directed
    // edge needs exactly one reversed mate; an open patch must not qualify.
    const points = new Map(), edges = new Set(), keys = new Uint32Array(p.length / 3);
    const stride = keys.length;
    for (let i = 0; i < stride; i++) {
        const xyz = p[3 * i] + ',' + p[3 * i + 1] + ',' + p[3 * i + 2];
        const key = points.get(xyz) ?? points.size;
        points.set(xyz, key);
        keys[i] = key;
    }
    if (points.size - ids.length / 6 !== 2)
        return false;
    let orientation = 0;
    for (let i = 0; i < ids.length; i++) {
        const j = i % 3 === 2 ? i - 2 : i + 1;
        const a = ids[i], c = ids[j];
        if (a >= stride || c >= stride)
            return false;
        const u = keys[a], v = keys[c];
        if (u === v || edges.has(u * stride + v))
            return false;
        edges.add(u * stride + v);
        if (i % 3 === 0) {
            const k = ids[i + 2] * 3;
            const ax = p[3 * a] - cx, ay = p[3 * a + 1] - cy, az = p[3 * a + 2] - cz;
            const bx = p[3 * c] - cx, by = p[3 * c + 1] - cy, bz = p[3 * c + 2] - cz;
            const side = (ay * bz - az * by) * (p[k] - cx) + (az * bx - ax * bz) * (p[k + 1] - cy) + (ax * by - ay * bx) * (p[k + 2] - cz);
            // The plane normal must be closer to radial than tangential.
            // A closed coarse polyhedron can also have cocircular vertices.
            const dx = p[k] - cx - ax, dy = p[k + 1] - cy - ay, dz = p[k + 2] - cz - az;
            const nx = (by - ay) * dz - (bz - az) * dy, ny = (bz - az) * dx - (bx - ax) * dz, nz = (bx - ax) * dy - (by - ay) * dx;
            if (2 * side * side <= rr * (nx * nx + ny * ny + nz * nz))
                return false;
            if (!orientation)
                orientation = Math.sign(side);
            if (!(orientation * side > 0))
                return false;
        }
    }
    for (const edge of edges)
        if (!edges.has(edge % stride * stride + Math.floor(edge / stride)))
            return false;
    return true;
}
// Bits 3 and 7 together describe a closed box. Neither an open rim
// nor a closed round can qualify as a post-and-sill source.
export const boxFlag = radialFlag | closedRoundFlag;
function closedBox(p, ids, b) {
    if (ids.length !== 36 || !(b[0] < b[4] && b[1] < b[5] && b[2] < b[6]))
        return false;
    // Every referenced point must be an exact corner, including UV seams.
    const corner = (j) => {
        let bits = 0;
        for (let k = 0; k < 3; k++) {
            const x = p[3 * j + k];
            if (x === b[k + 4])
                bits |= 1 << k;
            else if (x !== b[k])
                return -1;
        }
        return bits;
    };
    // Two complementary triangles per side, consistently wound. XOR of
    // the three corner IDs gives the missing fourth corner on that side.
    const missing = new Int8Array(6).fill(-1), edges = new Uint8Array(8);
    for (let i = 0; i < ids.length; i += 3) {
        const x = corner(ids[i]), y = corner(ids[i + 1]), z = corner(ids[i + 2]);
        if ((x | y | z) < 0 || x === y || y === z || x === z)
            return false;
        const axes = (x ^ y) | (x ^ z);
        if (axes !== 3 && axes !== 5 && axes !== 6)
            return false;
        const side = (axes === 6 ? 0 : axes === 5 ? 2 : 4) + Number((x & (7 ^ axes)) !== 0), hole = x ^ y ^ z;
        const was = missing[side];
        if (was === -1)
            missing[side] = hole;
        else if ((was ^ hole) === axes)
            missing[side] = -2;
        else
            return false;
        if ((edges[x] >> y | edges[y] >> z | edges[z] >> x) & 1)
            return false;
        edges[x] = edges[x] | 1 << y;
        edges[y] = edges[y] | 1 << z;
        edges[z] = edges[z] | 1 << x;
    }
    // Every geometric edge occurs twice by construction. With no repeated
    // directed edges, the second triangle necessarily traverses it in reverse.
    return true;
}
export function closedShell(p, ids, b) {
    return closedBox(p, ids, b) ? boxFlag : closedRound(p, ids, b) ? closedRoundFlag : 0;
}
const rounds = new WeakMap();
/** Whether a source carries the closed round certificate, asked before its
 * upload. One answer is kept for each revision of the source. */
export function isClosedRound(p, ids, revision = 0) {
    const known = rounds.get(p);
    if (known && known.ids === ids && known.revision === revision)
        return known.round;
    const b = new Float32Array([Infinity, Infinity, Infinity, 0, -Infinity, -Infinity, -Infinity, 0]);
    for (let i = 0; i < p.length; i++) {
        const k = i % 3;
        b[k] = Math.min(b[k], p[i]);
        b[k + 4] = Math.max(b[k + 4], p[i]);
    }
    const round = closedShell(p, ids, b) === closedRoundFlag;
    rounds.set(p, { ids, revision, round });
    return round;
}
