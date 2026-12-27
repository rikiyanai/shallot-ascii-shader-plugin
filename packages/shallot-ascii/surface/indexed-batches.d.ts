export interface IndexedSource {
    positions: GPUBuffer;
    quant: GPUBuffer;
    indices: GPUBuffer;
    counts: GPUBuffer;
    countOffset: number;
    indexBase: number;
    capacity: number;
}
export interface IndexedInstance {
    source: IndexedSource;
    transform: Float32Array;
    domain: number;
    instance: number;
    paint?: number;
}
export declare class IndexedBatches {
    private device;
    private camera;
    private formats;
    private groups;
    private compute;
    private pipeline;
    constructor(device: GPUDevice, camera: GPUBuffer, raster: string, formats: readonly GPUTextureFormat[]);
    private record;
    prepare(encoder: GPUCommandEncoder, input: IndexedInstance[]): void;
    draw(pass: GPURenderPassEncoder): void;
    dispose(): void;
}
