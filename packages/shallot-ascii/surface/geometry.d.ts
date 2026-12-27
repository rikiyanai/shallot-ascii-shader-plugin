import { type IndexedSource } from './indexed-batches.ts';
export interface PhysicalOwner {
    owner: string;
    sourceDomain: number;
    instanceReference: number;
}
export interface WeightedSourcePose {
    partCount: number;
    influences: number;
    joints: Uint32Array;
    weights: Float32Array;
    palette: Float32Array;
    bindPalette: Float32Array;
}
export interface PhysicalGeometry extends PhysicalOwner {
    positions: Float32Array;
    indices: Uint32Array;
    revision: number;
    worldFromSource?: Float32Array;
    indexed?: IndexedSource;
    directionalEdges?: Uint32Array;
    weightedSkin?: WeightedSourcePose;
    morphed?: boolean;
    /** Water has no fixed form of its own to outline. */
    surface?: 'liquid';
    lines?: Float32Array;
    albedo?: readonly number[];
    diffuse?: readonly number[];
    unlit?: boolean;
    /** The placement is the whole pose: no program moves these vertices. */
    rigid?: boolean;
    /** What each triangle is made of, one word from faceMaterial() each. */
    faceMaterials?: Uint32Array;
    cameraCleared?: Uint8Array;
    /** The sides that show. Both, when nothing says otherwise. */
    faces?: Faces;
}
export type Faces = 'front' | 'both' | 'back';
/** Kinds of matter with marks of their own. */
export declare const matter: {
    readonly plain: 0;
    readonly wood: 1;
    readonly foliage: 2;
    readonly turf: 3;
    readonly rock: 4;
};
/** One triangle's word: the source's own material number and its matter. */
export declare const faceMaterial: (id: number, kind?: keyof typeof matter) => number;
export declare function physicalOwner(sourceDomain: number, instanceReference: number): {
    sourceDomain: number;
    instanceReference: number;
    owner: string;
};
export declare const identity: Float32Array<ArrayBuffer>;
export declare const compact: string;
/** The picture's targets: normal and distance, owner and instance, traits.
 * Every one holds at most 64 bits. Desktop chips clear a wider target pixel by
 * pixel, which took as long as drawing the scene. */
export declare const pictureFormats: readonly ['rgba16float', 'rg32uint', 'r32uint'];
export declare const raster: string;
export declare function partBounds(p: Float32Array, ids: Uint32Array): Float32Array<ArrayBuffer>;
export declare class Geometry {
    private device;
    private camera;
    private instances;
    private indexed?;
    private pages;
    private meshes;
    private frame;
    private recent;
    private cursor;
    private project?;
    private cull;
    private shown;
    private draw;
    private open;
    private lines;
    private paths;
    private path;
    constructor(device: GPUDevice, camera: GPUBuffer);
    private buffer;
    private upload;
    encode(encoder: GPUCommandEncoder, geometry: readonly PhysicalGeometry[], colors: GPUTextureView[], depth: GPUTextureView, field: GPUBuffer, layer?: {
        index: number;
        count: number;
        width: number;
        height: number;
    }, extra?: (pass: GPURenderPassEncoder) => void): void;
    private collect;
    private retire;
    dispose(): void;
}
