// Rigid features are baked once per unique mesh. Each octahedral tile holds
// 96 segments (16 bytes each), ordered by coverage and authored importance.
export const tileCapacity = 96;
export const atlasWords = 64 * tileCapacity * 4;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const N = 64;
export function bakeDirectionalEdges(vertices, indices, stride, paths) {
    const out = new Uint32Array(atlasWords), lo = [Infinity, Infinity, Infinity], hi = lo.map(x => -x);
    for (let i = 0; i < vertices.length; i += stride)
        for (let j = 0; j < 3; j++) {
            lo[j] = Math.min(lo[j], vertices[i + j]);
            hi[j] = Math.max(hi[j], vertices[i + j]);
        }
    const size = hi.map((v, i) => Math.max(1e-6, v - lo[i])), centre = lo.map((v, i) => v + size[i] / 2);
    const scale = (N - 3) / Math.hypot(...size);
    const xyz = new Float32Array(vertices.length / stride * 3);
    const encode = (p, i) => Math.round(65535 * Math.min(1, Math.max(0, (p[i] - lo[i]) / size[i])));
    for (let tile = 0; tile < 64; tile++) {
        let x = tile % 8 * 2 / 7 - 1, y = Math.floor(tile / 8) * 2 / 7 - 1;
        const z = 1 - Math.abs(x) - Math.abs(y);
        if (z < 0)
            [x, y] = [Math.sign(x) * (1 - Math.abs(y)), Math.sign(y) * (1 - Math.abs(x))];
        const eye = unit([x, y, z]), right = unit(cross([0, 1, 0], eye)), up = cross(eye, right);
        const project = (p, axis) => (dot(p, axis) - dot(centre, axis)) * scale + N / 2;
        const depth = new Float32Array(N * N).fill(-Infinity);
        for (let i = 0, v = 0; i < vertices.length; i += stride, v += 3) {
            for (const [j, axis] of [right, up, eye].entries())
                xyz[v + j] = ((vertices[i] - centre[0]) * axis[0] + (vertices[i + 1] - centre[1]) * axis[1] + (vertices[i + 2] - centre[2]) * axis[2]) * scale + N / 2;
        }
        // Temporary orthographic depth for this direction only. No image is shipped.
        for (let i = 0; i < indices.length; i += 3) {
            const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
            const ax = xyz[a], ay = xyz[a + 1], bx = xyz[b], by = xyz[b + 1], cx = xyz[c], cy = xyz[c + 1];
            const det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            if (Math.abs(det) < 1e-9)
                continue;
            const x1 = Math.max(ax, bx, cx), y1 = Math.max(ay, by, cy);
            for (let v = Math.ceil(Math.min(ay, by, cy)); v <= y1; v++)
                for (let u = Math.ceil(Math.min(ax, bx, cx)); u <= x1; u++) {
                    const q = ((u - ax) * (cy - ay) - (v - ay) * (cx - ax)) / det, r = ((v - ay) * (bx - ax) - (u - ax) * (by - ay)) / det;
                    if (q >= 0 && r >= 0 && q + r <= 1)
                        depth[v * N + u] = Math.max(depth[v * N + u], xyz[a + 2] * (1 - q - r) + xyz[b + 2] * q + xyz[c + 2] * r);
                }
        }
        const runs = [];
        function retain(points, kind, rank, id) {
            if (points.length < 2)
                return;
            // Simplify a connected run as a unit, retaining its original endpoints.
            const simple = [points[0]];
            function split(a, b, level) {
                const p = points[a], q = points[b], d = q.map((v, k) => v - p[k]);
                let error = kind === 2 ? 0.32 : 0.85, at = -1;
                if (level < 3)
                    for (let i = a + 1; i < b; i++) {
                        const e = points[i].map((v, k) => v - p[k]);
                        const t = Math.min(1, Math.max(0, dot(d, e) / Math.max(1e-12, dot(d, d))));
                        const dist = scale * Math.hypot(...e.map((v, k) => v - t * d[k]));
                        if (dist > error) {
                            error = dist;
                            at = i;
                        }
                    }
                if (at < 0)
                    simple.push(q);
                else {
                    split(a, at, level + 1);
                    split(at, b, level + 1);
                }
            }
            split(0, points.length - 1, 0);
            let length = 0;
            for (let i = 1; i < simple.length; i++) {
                const d = simple[i].map((v, k) => v - simple[i - 1][k]);
                length += scale * Math.hypot(dot(d, right), dot(d, up));
            }
            // Continuous rim support is useful even for unauthored sources. A
            // long turn outranks isolated fragments at the same projected scale.
            if (kind === 1)
                rank = length >= 9 ? 5 : length >= 4 ? 4 : 3;
            if (length >= 0.65)
                runs.push({ points: simple, kind, rank, id, score: rank * Math.sqrt(length) });
        }
        paths.forEach((path, i) => {
            const visible = path.points.some(p => {
                const u = Math.round(project(p, right)), v = Math.round(project(p, up));
                return u >= 0 && u < N && v >= 0 && v < N && project(p, eye) >= depth[v * N + u] - 2;
            });
            if (visible)
                retain([...path.points], 2, Math.max(4, Math.min(7, Math.round(path.rank) + 3)), i + 1);
        });
        let next = paths.length + 1;
        for (const transpose of [false, true]) {
            let previous = new Map();
            for (let row = 1; row < N - 1; row++) {
                const current = new Map();
                const sample = (u) => depth[transpose ? u * N + row : row * N + u];
                const point = (u) => centre.map((v, k) => v + ((u - N / 2) * (transpose ? up : right)[k] + (row - N / 2) * (transpose ? right : up)[k] + (sample(u) - N / 2) * eye[k]) / scale);
                let last = -1;
                for (let u = 1; u < N - 1; u++) {
                    const z = sample(u);
                    if (!Number.isFinite(z))
                        continue;
                    if (last >= 0 && u - last >= 3 && u - last <= 14 && Math.abs(z - sample(last)) < 10)
                        retain([point(last), point(u)], 3, 7, next++);
                    last = u;
                    for (const side of [-1, 1]) {
                        const neighbor = sample(u + side);
                        if (z - neighbor < 2.2)
                            continue;
                        const k = u + (side === 1 ? N : 0);
                        let chain;
                        for (const offset of [0, 1, -1, 2, -2]) {
                            const candidate = previous.get(k + offset);
                            if (candidate && Math.abs(project(candidate.at(-1), eye) - z) < 4) {
                                chain = candidate;
                                previous.delete(k + offset);
                                break;
                            }
                        }
                        chain ??= [];
                        chain.push(point(u));
                        current.set(k, chain);
                    }
                }
                for (const chain of previous.values())
                    retain(chain, 1, 3, next++);
                previous = current;
            }
            for (const chain of previous.values())
                retain(chain, 1, 3, next++);
        }
        let count = 0, gaps = 0;
        runs.sort((a, b) => b.score - a.score);
        for (const run of runs) {
            if (count + run.points.length - 1 > tileCapacity)
                continue;
            if (run.kind === 3 && gaps++ >= 16)
                continue;
            for (let j = 1; j < run.points.length; j++) {
                const a = run.points[j - 1], b = run.points[j], offset = (tile * tileCapacity + count++) * 4;
                out[offset] = encode(a, 0) | (encode(a, 1) << 16);
                out[offset + 1] = encode(a, 2) | (encode(b, 0) << 16);
                out[offset + 2] = encode(b, 1) | (encode(b, 2) << 16);
                out[offset + 3] = run.kind | (run.rank << 2) | (j << 5) | (run.id << 10);
            }
        }
    }
    return out;
}
