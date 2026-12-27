export declare const tileCapacity = 96;
export declare const atlasWords: number;
type P = readonly number[];
export declare function bakeDirectionalEdges(vertices: Float32Array, indices: Uint32Array, stride: number, paths: readonly {
    points: readonly P[];
    rank: number;
}[]): Uint32Array<ArrayBuffer>;
export {};
