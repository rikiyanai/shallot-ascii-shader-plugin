// The triangles behind a packed mesh, and the poses that move them. The engine
// keeps neither on the CPU side; MAIN draws from both.
import { after, before, engine, once } from './engine-source.mjs';

const encoder = `
interface EncodedMesh {
    bounds: [number, number, number, number];
    quant: Float32Array;
    words: Uint32Array;
    positions: Float32Array;
}
const encodedMeshes = new WeakMap<Float32Array, EncodedMesh>();

/** Encode a mesh before it is added, so the frame that packs its family only copies words.
 * The vertices must not change between this call and that frame. */
export function prepareMesh(vertices: Float32Array): void {
    const count = vertices.length / VERTEX_FLOATS;
    const quant = new Float32Array(MESH_QUANT_FLOATS);
    const words = new Uint32Array(count * 4);
    encodeMesh(vertices, 0, count, quant, 0, words);
    encodedMeshes.set(vertices, { bounds: meshBounds(vertices), quant, words, positions: meshPositions(vertices, 0, count) });
}

/** Each early encoding serves one family. A mesh added again is encoded from its vertices of that moment. */
export function takeEncodedMesh(vertices: Float32Array): EncodedMesh | undefined {
    const ready = encodedMeshes.get(vertices);
    encodedMeshes.delete(vertices);
    return ready;
}

/** The exact positions, which the quantized streams no longer hold. */
export function meshPositions(vertices: Float32Array, first: number, count: number): Float32Array {
    const positions = new Float32Array(count * 3);
    for (let v = 0, i = first * VERTEX_FLOATS; v < count; v++, i += VERTEX_FLOATS) {
        positions[v * 3] = vertices[i];
        positions[v * 3 + 1] = vertices[i + 1];
        positions[v * 3 + 2] = vertices[i + 2];
    }
    return positions;
}

export function joinIndices(target: Uint32Array, at: number, indices: Uint32Array, vertexBase: number): void {
    for (let i = 0, count = indices.length; i < count; i++) target[at + i] = indices[i] + vertexBase;
}

function quantLane(value: number, low: number, extent: number): number {
    // a degenerate axis (extent 0 — a flat quad's z) writes 0 → decode returns the offset
    if (extent === 0) return 0;
    // Round once to the nearest lattice point against the stored f32 extent. Rounding the
    // normalized input to f32 first can select a point beyond half a quantization step.
    const t = (value - low) / extent;
    return Math.round((t < 0 ? 0 : t > 1 ? 1 : t) * 65535);
}

/** One mesh's quantization header and words, without its meshId. */
function encodeMesh(vertices: Float32Array, first: number, count: number, quant: Float32Array, q: number, main: Uint32Array): void {
    const start = first * VERTEX_FLOATS;
    const end = start + count * VERTEX_FLOATS;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, u0 = Infinity, v0 = Infinity;
    let x1 = -Infinity, y1 = -Infinity, z1 = -Infinity, u1 = -Infinity, v1 = -Infinity;
    for (let i = start; i < end; i += VERTEX_FLOATS) {
        x0 = Math.min(x0, vertices[i]);
        x1 = Math.max(x1, vertices[i]);
        y0 = Math.min(y0, vertices[i + 1]);
        y1 = Math.max(y1, vertices[i + 1]);
        z0 = Math.min(z0, vertices[i + 2]);
        z1 = Math.max(z1, vertices[i + 2]);
        u0 = Math.min(u0, vertices[i + 3]);
        u1 = Math.max(u1, vertices[i + 3]);
        v0 = Math.min(v0, vertices[i + 7]);
        v1 = Math.max(v1, vertices[i + 7]);
    }
    if (count === 0) x0 = x1 = y0 = y1 = z0 = z1 = u0 = u1 = v0 = v1 = 0;
    const ex = Math.fround(x1 - x0), ey = Math.fround(y1 - y0), ez = Math.fround(z1 - z0);
    const eu = Math.fround(u1 - u0), ev = Math.fround(v1 - v0);
    quant.set([x0, y0, z0, u0, ex, ey, ez, v0, eu, ev, 0, 0], q);
    for (let i = start, w = first * 4; i < end; i += VERTEX_FLOATS, w += 4) {
        main[w] = quantLane(vertices[i], x0, ex) | (quantLane(vertices[i + 1], y0, ey) << 16);
        main[w + 1] = quantLane(vertices[i + 2], z0, ez);
        main[w + 2] = octEncode(vertices[i + 4], vertices[i + 5], vertices[i + 6]);
        main[w + 3] = quantLane(vertices[i + 3], u0, eu) | (quantLane(vertices[i + 7], v0, ev) << 16);
    }
}

export function quantizeMeshes(
    vertices: Float32Array,
    slices: { vertexBase: number; vertexCount: number }[],
    encoded: readonly (EncodedMesh | undefined)[] = [],
): QuantStreams {
    const vertexCount = vertices.length / VERTEX_FLOATS;
    const main = new Uint32Array(vertexCount * 4);
    const position = new Uint32Array(vertexCount * 2);
    const quant = new Float32Array(slices.length * MESH_QUANT_FLOATS);
    slices.forEach((s, meshId) => {
        if (meshId > 0xffff)
            throw new Error(
                \`quantizeMeshes: \${slices.length} meshes exceeds the 16-bit meshId cap (65535) per family\`,
            );
        const ready = encoded[meshId];
        if (ready) {
            quant.set(ready.quant, meshId * MESH_QUANT_FLOATS);
            main.set(ready.words, s.vertexBase * 4);
        } else
            encodeMesh(vertices, s.vertexBase, s.vertexCount, quant, meshId * MESH_QUANT_FLOATS, main);
        const id = meshId << 16;
        for (let v = s.vertexBase, end = v + s.vertexCount; v < end; v++) {
            position[v * 2] = main[v * 4];
            position[v * 2 + 1] = main[v * 4 + 1] |= id;
        }
    });
    return { main, position, quant };
}
`.trimStart();

export function mesh(source) {
  const from = source.indexOf('function quantizeMeshes(\n'), to = source.indexOf('\n// No bind group holds a placeholder:', from);
  if (from < 0 || to < 0) throw Error('Unsupported package source: mesh quantizer');
  source = source.slice(0, from) + encoder + source.slice(to);
  source = once(source, '    const bounds = meshBounds(spec.vertices);\n',
    '    const bounds = encodedMeshes.get(spec.vertices)?.bounds ?? meshBounds(spec.vertices);\n', 'mesh bounds');
  source = once(source, '        for (let i = 0; i < m.indices.length; i++)\n            indices[indexBase + i] = m.indices[i] + vertexBase;\n',
    '        joinIndices(indices, indexBase, m.indices, vertexBase);\n', 'joined indices');
  source = once(source, '    const q = quantizeMeshes(packed.vertices, packed.slices);\n',
    '    const encoded = staged.map((m) => takeEncodedMesh(m.vertices));\n    const q = quantizeMeshes(packed.vertices, packed.slices, encoded);\n', 'family encoding');
  source = once(source, '    for (const s of packed.slices) {\n', '    for (const [index, s] of packed.slices.entries()) {\n', 'family slices');
  source = after(source, '            bounds: bounds.get(s.handle),\n', `            sourceGeometry: {
                positions: encoded[index]?.positions ?? meshPositions(packed.vertices, s.vertexBase, s.vertexCount),
                indices: new Uint32Array(staged[index].indices),
                revision: 0,
                deformation: staged[index].attributes?.deformation?.data,
            },
`, 'packed mesh');
  source = before(source, '    /** \`true\` while \`Meshes.add\`\'s data waits', `    /** The triangles of a typed-array mesh, before any shader moves them. */
    sourceGeometry?: { positions: Float32Array; indices: Uint32Array; revision: number; deformation?: ArrayBufferView };
`, 'mesh record');
  const rows = `    /** The live glTF poses. One vec4u of offsets for each entity: firstJoint + 1, firstWeight + 1, weightCount. */
    deformation?: { offsets: Uint32Array; joints: Float32Array; weights: Float32Array; deltas: Float32Array };
`;
  source = after(source, 'interface MeshRegistry extends Iterable<Mesh> {\n', rows, 'mesh registry');
  return after(source, 'class MeshRegistryImpl implements MeshRegistry {\n', rows, 'mesh registry class');
}
export function skinning(source) {
  source = once(source, 'import { MeshInstance, MeshPlugin } from "../../core/mesh";',
    'import { Meshes, MeshInstance, MeshPlugin } from "../../core/mesh";', 'skinning imports');
  return after(source, '        queue.writeTexture(this._offsetTarget, this._offsets, this._offsetLayout, this._offsetSize);', `
        this._world.resource(Meshes).deformation = {
            offsets: this._offsets,
            joints: this.matrices,
            weights: this.morph.weights,
            deltas: this.morph["_deltas"],
        };`, 'pose upload');
}
/** Packing a large model was one uninterrupted step inside a frame. Each large
 * mesh is encoded in a step of its own while its scene still loads. */
export function scene(source) {
  source = once(source, '    signal.throwIfAborted();\n    onProgress?.(0.5);\n', `    signal.throwIfAborted();
    // A mesh this large takes milliseconds to encode.
    for (const mesh of scene.meshes) {
        if (mesh.vertices.length < 4096 * 8) continue;
        await new Promise<void>((next) => {
            const { port1, port2 } = new MessageChannel();
            port1.onmessage = () => {
                port1.close();
                next();
            };
            port2.postMessage(0);
        });
        signal.throwIfAborted();
        prepareMesh(mesh.vertices);
    }
    onProgress?.(0.5);
`, 'scene loader');
  return after(source, 'import { Meshes, type MeshHandle, MeshInstance } from "../../core/mesh";\n',
    'import { prepareMesh } from "../../core/mesh/mesh";\n', 'scene imports');
}
export const meshSource = { files: {
  [engine + 'core/mesh/mesh.ts']: mesh,
  [engine + 'extras/gltf/skinning.ts']: skinning,
  [engine + 'extras/gltf/scene.ts']: scene,
} };
