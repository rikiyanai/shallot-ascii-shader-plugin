import { type PhysicalGeometry } from '../surface/geometry.ts';
import { type NativeMaterials } from '../surface/native-materials.ts';
import type { NativeLabel } from '../ink/text-details.ts';
import { type MainTextFrame, type PageState } from './controller.ts';
export interface PhysicalPresentationInput {
    width: number;
    height: number;
    targetWidth: number;
    targetHeight: number;
    clipFromWorld: Float32Array;
    lighting?: Float32Array;
    points?: GPUBuffer;
    native?: NativeMaterials;
    worldFromClip?: Float32Array;
    geometry: readonly PhysicalGeometry[];
    labels?: readonly NativeLabel[];
    fog?: readonly number[];
    casts?: boolean;
    light?: readonly number[];
    mode?: string;
    pose?: {
        eye: ArrayLike<number>;
        forward?: ArrayLike<number>;
        focalPixels?: number;
        perspective?: boolean;
    };
}
declare const pageStages: readonly ['sections', 'joinRuns', 'measure', 'curves', 'admit', 'axes', 'rows', 'lettering', 'pointMarks'];
type PageStages = Record<typeof pageStages[number], GPUComputePipeline>;
type PagePrograms = {
    stages?: PageStages;
    ready: Promise<void>;
};
/** The long programs behind every page, compiled once for a device and off its
 * graphics thread. A blocking compile stops the browser's graphics process,
 * which is ended when it does not answer for too long. Hosts await `ready`
 * under their loading screen, so that play does not start unseen. */
export declare function pagePrograms(device: GPUDevice): PagePrograms;
export declare class PhysicalFrame {
    private programs;
    readonly controller: PageState;
    private lighting;
    private geometry;
    private materials;
    private paint?;
    private layers;
    private camera;
    private font;
    private rowEnds;
    private spaces;
    private stream;
    private pages;
    private queuedBytes;
    private discardPages;
    private takePage;
    private expirePages;
    private displayed?;
    private displayEpoch;
    private settled?;
    private field?;
    private regions?;
    private intervalKeys?;
    private intervals?;
    private mesh;
    private drawing;
    private ink;
    private textures;
    private views;
    private tickets;
    private shown?;
    private spans?;
    private history?;
    private previousClip?;
    private labels?;
    private width;
    private height;
    private limit;
    private serial;
    private generation;
    private pending;
    private sink;
    private waiting;
    private buffer;
    /** Settles when pages can be drawn; rejects when a program cannot compile. */
    get ready(): Promise<void>;
    static create(device: GPUDevice, format: GPUTextureFormat, progress?: (x: number, s?: string) => void): Promise<PhysicalFrame>;
    /** Material programs that are still compiling. */
    get compiling(): number;
    private device;
    constructor(device: GPUDevice, format: GPUTextureFormat, control?: PageState);
    /** Drops the page and everything of its size. The next `encode` starts anew. */
    release(): void;
    private resize;
    private ticket;
    readyPresentation(_input: PhysicalPresentationInput): boolean;
    requestPresentation(): void;
    nextTextFrame(): Promise<MainTextFrame>;
    setTextSink(sink: typeof this.sink): void;
    discardFrame(encoder?: GPUCommandEncoder): void;
    encode(input: PhysicalPresentationInput & {
        layers?: PhysicalPresentationInput[];
        encoder: GPUCommandEncoder;
        target?: GPUTextureView;
        engineFrame: number;
    }): (submitted?: Promise<unknown>) => void;
    private gapText;
    private orderedRows;
    private plainLetters;
    private displayRows;
    private readMarks;
    private export;
    dispose(): void;
}
export {};
