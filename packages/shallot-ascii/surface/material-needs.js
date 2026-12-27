// What an entity's material says about its surface. Kept apart from the GPU
// passes, whose shaders must load without an engine.
import { MeshInstance, MeshMaterial, Materials } from '@dylanebert/shallot';
import * as d from 'typegpu/data';
import { standardPalette } from './source-material.js';
import { AlphaModeCode, BaseColor, CullModeCode, MaterialTypes, StandardMaterialInput } from '@dylanebert/shallot/standard/rendering';
const offset = (read) => d.memoryLayoutOf(StandardMaterialInput, read).offset;
const input = {
    images: [offset(row => row.baseColorTexture), offset(row => row.normalMapTexture), offset(row => row.metallicRoughnessTexture),
        offset(row => row.occlusionTexture), offset(row => row.emissiveTexture)],
    color: offset(row => row.baseColor), metallic: offset(row => row.metallic), emissive: offset(row => row.emissive), unlit: offset(row => row.unlit),
};
const palette = { color: input.color, texture: input.images[0], unlit: input.unlit, blend: AlphaModeCode.Blend };
/** The constant colour of an entity's surface; null when it shows nothing at
 * all. The colour component overrides the material's colour as a unit, before
 * vertex and image multiplication. */
export function standardPaint(world) {
    const registry = world.resource(MaterialTypes), standard = registry.ids.get(Materials);
    const row = standardPalette(standard === undefined ? undefined : registry.sources[standard], palette);
    const materials = world.storage(MeshMaterial);
    return (id) => {
        const entry = world.has(id, MeshMaterial) && materials.type.get(id) === standard ? row(materials.material.get(id)) : undefined;
        const color = world.has(id, BaseColor) ? world.storage(BaseColor).color : undefined;
        // Exactly zero Blend contributes neither colour nor depth. Nonzero
        // alpha still takes the existing nearest-surface path. Premultiplied,
        // additive and custom shaders have different source factors.
        if (entry?.blend && (color ? color.w.get(id) : entry.alpha) === 0)
            return null;
        if (color)
            return { diffuse: [color.x.get(id), color.y.get(id), color.z.get(id)], unlit: entry?.unlit ?? false };
        return entry;
    };
}
/** The sides of an entity's surface that its material shows. */
export function materialFaces(world) {
    const { sources } = world.resource(MaterialTypes), materials = world.storage(MeshMaterial);
    const names = { [CullModeCode.Back]: 'front', [CullModeCode.None]: 'both', [CullModeCode.Front]: 'back' };
    return (id) => {
        if (!world.has(id, MeshMaterial))
            return;
        const source = sources[materials.type.get(id)];
        return names[source ? source.cullMode?.(materials.material.get(id)) ?? CullModeCode.Back : materials.cullMode.get(id)];
    };
}
/** Whether an entity's mesh stays as it is: its material has no vertex program,
 * and neither the material nor the instance reserves room for one. */
export function rigidMeshes(world) {
    const { types, sources } = world.resource(MaterialTypes), materials = world.storage(MeshMaterial), room = world.storage(MeshInstance).cullBounds;
    return (id) => {
        const type = world.has(id, MeshMaterial) ? materials.type.get(id) : 0;
        return !types[type]?.vertex && !sources[type]?.cullBounds && !(room.w.get(id) >= 0);
    };
}
/** What one constant diffuse colour cannot say about an entity's material.
 * A metal's diffuse part is its colour times (1 - metallic). Up to one half,
 * that part still carries most of the light, so the flat colour tells the
 * look; past one half, reflection does and the engine's program is needed. A blended surface with no light on it, such as smoke, is a flat
 * colour patch and keeps its own form: only a lit skin shows as glass. */
export function materialNeeds(world) {
    const registry = world.resource(MaterialTypes), standard = registry.ids.get(Materials);
    const materials = world.storage(MeshMaterial), rows = new Map();
    return (id) => {
        if (!world.has(id, MeshMaterial))
            return;
        const type = materials.type.get(id), row = materials.material.get(id), source = registry.sources[type];
        if (!source || !registry.types[type])
            return;
        const mode = source.alphaMode(row);
        // Multiply needs the colour underneath, which this target does not hold.
        if (mode === AlphaModeCode.Multiply)
            return;
        const blended = mode === AlphaModeCode.Blend || mode === AlphaModeCode.Premultiplied;
        if (type !== standard)
            return { glass: blended || mode === AlphaModeCode.Add, unlit: false };
        let entry = rows.get(row);
        if (!entry) {
            const at = row * source.table.rowBytes, view = source.table.view;
            if (at + source.table.rowBytes > view.byteLength)
                return;
            const images = input.images.some(image => view.getInt32(at + image, true) >= 0);
            const glow = [0, 4, 8].some(lane => view.getFloat32(at + input.emissive + lane, true) > 0);
            entry = { glass: false, mode, alpha: view.getFloat32(at + input.color + 12, true), unlit: view.getUint32(at + input.unlit, true) !== 0,
                plain: !images && !glow && view.getFloat32(at + input.metallic, true) <= .5 };
            rows.set(row, entry);
        }
        const alpha = world.has(id, BaseColor) ? world.storage(BaseColor).color.w.get(id) : entry.alpha;
        const glass = !entry.unlit && (mode === AlphaModeCode.Add || (blended && alpha > 0 && alpha < 1));
        return glass || !entry.plain ? { glass, unlit: entry.unlit } : undefined;
    };
}
