// Cache row-constant inputs for this view only. Never decode a custom
// shader's parameters as a standard row or guess a texture's pigment.
export function standardPalette(source, layout) {
    const table = source?.table;
    const palette = new Map();
    return (row) => {
        if (!source || !table)
            return;
        const cached = palette.get(row);
        if (cached)
            return cached;
        const offset = row * table.rowBytes, view = table.view, at = offset + layout.color;
        if (offset + layout.unlit + 4 > view.byteLength)
            return;
        const solid = view.getInt32(offset + layout.texture, true) < 0;
        const entry = {
            diffuse: solid ? [view.getFloat32(at, true), view.getFloat32(at + 4, true), view.getFloat32(at + 8, true)] : undefined,
            unlit: solid && view.getUint32(offset + layout.unlit, true) !== 0,
            alpha: view.getFloat32(at + 12, true), blend: source.alphaMode(row) === layout.blend,
        };
        palette.set(row, entry);
        return entry;
    };
}
