/** Orthographic reverse-Z units per vertical pixel. Perspective already
 * supplies reciprocal depth in the fragment's W component. */
export declare function depthPerPixel(clip: Float32Array, height: number): number;
/** Orthographic cameras carry their view axis in Z, perspective in W.
 * Never reproject between the two, across a cut, or from a degenerate view. */
export declare function relatedViews(a: Float32Array, b: Float32Array): boolean;
