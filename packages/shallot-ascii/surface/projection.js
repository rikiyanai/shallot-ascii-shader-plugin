// Clip matrices use column-major storage. Translation changes clip[15]
// during perspective travel, but never changes the spatial part of W.
function orthographic(m) {
    return m[3] === 0 && m[7] === 0 && m[11] === 0;
}
function axisLength(m, i) {
    return Math.hypot(m[i], m[i + 4], m[i + 8]);
}
/** Orthographic reverse-Z units per vertical pixel. Perspective already
 * supplies reciprocal depth in the fragment's W component. */
export function depthPerPixel(clip, height) {
    if (!orthographic(clip))
        return 0;
    const scale = height * axisLength(clip, 1);
    return scale > 0 ? 2 * axisLength(clip, 2) / scale : 0;
}
/** Orthographic cameras carry their view axis in Z, perspective in W.
 * Never reproject between the two, across a cut, or from a degenerate view. */
export function relatedViews(a, b) {
    const ortho = orthographic(b);
    if (orthographic(a) !== ortho)
        return false;
    const i = ortho ? 2 : 3;
    const dot = a[i] * b[i] + a[i + 4] * b[i + 4] + a[i + 8] * b[i + 8];
    const scale = axisLength(a, i) * axisLength(b, i);
    return scale > 0 && dot >= .95 * scale;
}
