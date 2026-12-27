export function attachTextViewports(base, insets) {
    const display = base.displayText, suspend = base.suspendText;
    base.displayText = () => {
        if (!insets.size)
            return display();
        const pages = [display()];
        for (const { reader, rect } of insets.values()) {
            pages.push(reader.displayText().then(frames => frames.map(frame => ({ ...frame, viewport: rect }))));
        }
        return Promise.all(pages).then(([main, ...others]) => main.length ? [...main, ...others.flat()] : []);
    };
    base.suspendText = () => { suspend?.(); for (const { reader } of insets.values())
        reader.suspendText?.(); };
}
/** Optional single-glyph locator for a camera whose physical marker can be
 * smaller than a text cell. Authoring chooses the camera and tracked entity. */
export const CameraLocators = { create: () => new Map() };
export function locatorLabel(camera, entity, m, x, y, z, width, height) {
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (w <= 0)
        return;
    const u = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w;
    const v = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
    const depth = (m[2] * x + m[6] * y + m[10] * z + m[14]) / w;
    if (Math.abs(u) > 1 || Math.abs(v) > 1 || depth < 0 || depth > 1)
        return;
    // @ advances one 11px native space. Snap its origin to writable whitespace.
    const left = Math.max(0, Math.round(((1 + u) * width / 2 - 5.5) / 5) * 5);
    return { id: String(entity), reference: entity, text: '@', anchor: [left, (1 - v) * height / 2], pivot: [0, 0],
        justify: 0, maxEmWidth: 1, depthBias: -1, opacity: 1, color: 0xa32416, camera: String(camera) };
}
