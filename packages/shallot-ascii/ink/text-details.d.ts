/** Live point sources use the simulation's existing vec4f storage buffer. */
/** One line of text that a game places in its scene. */
export interface NativeLabel {
    depth?: number;
    id: string;
    reference: number;
    text: string;
    anchor: readonly number[];
    pivot: readonly number[];
    justify: number;
    maxEmWidth: number;
    depthBias: number;
    opacity: number;
    color: number;
    camera: string;
}
export declare const TextPoints: {
    create: () => {
        source: undefined | (() => GPUBuffer | null);
    };
};
export declare const TextGauge: {
    create: () => {
        pair: undefined | (() => {
            bar: number;
            backing: number;
        });
    };
};
export declare function fitGap(left: number, right: number, x: number, size: number, edge: boolean, mote?: boolean): number | undefined;
/** A label made for a dark scene is too light for paper and turns to ink. Judge
 * its brightness: as one number, every red is larger than a light grey. */
export declare function labelInk(color: number): number;
/** Merge sparse projected points into the true, proportional spaces between
 * strokes. Never move a contour or use impossible whitespace to fit a mote. */
export declare function placeDetails(words: Uint32Array, width: number, advance: (index: number) => number): Uint32Array<ArrayBufferLike>;
/** Engine arrowheads store their two wings together. Negative pen pressure
 * starts a new subpath so consecutive, unrelated lines never get connected. */
export declare function linePaths(state: {
    f32: Float32Array;
    u32: Uint32Array;
    layers: Uint32Array;
}, count: number, stride: number, mask: number): Float32Array<ArrayBuffer>;
export declare const pointShader: (dot: number) => string;
/** Sprite quads span [0,1] in local xy. A screen billboard uses camera
 * right and up, retaining the instance scales, size and normalized pivot. */
export declare function screenQuad(model: Float32Array, inverse: ArrayLike<number>, w: number, h: number, ax?: number, ay?: number): Float32Array<ArrayBuffer>;
