import type { MaterialReceiverDraw } from '@dylanebert/shallot/standard/rendering';
import type { PaintDisplay } from '@dylanebert/shallot/rendering';
import { type PhysicalGeometry } from './geometry.ts';
/** One view's native programs, prepared by the host for this frame. */
export interface NativeMaterials {
    format: GPUTextureFormat;
    depthFormat: GPUTextureFormat;
    receivers: readonly MaterialReceiverDraw[];
    /** What each member of a receiver looks like without its program. */
    plain: ReadonlyMap<number, {
        form: PhysicalGeometry;
        unlit: boolean;
    }>;
    draw(pass: GPURenderPassEncoder, receivers: readonly MaterialReceiverDraw[]): void;
    /** The camera's own exposure, grading and tone curve. Alpha stays as drawn. */
    compileDisplay(): Promise<PaintDisplay>;
    display(show: PaintDisplay, encoder: GPUCommandEncoder, input: GPUTextureView, output: GPUTextureView): void;
}
/** A receiver kind whose surfaces let light through. */
export declare const glassKind = 1;
/** A picture split by which programs can run now. */
export interface SettledForms {
    geometry: readonly PhysicalGeometry[];
    glass: readonly PhysicalGeometry[];
    /** Entities whose own vertex program replaces their rest geometry. */
    shapes: readonly {
        draw: MaterialReceiverDraw;
        rest: readonly PhysicalGeometry[];
    }[];
    native?: {
        source: NativeMaterials;
        receivers: readonly MaterialReceiverDraw[];
        show: PaintDisplay;
    };
}
/** GPU resources exist only once a view shows such a material. */
export declare class NativeMaterialPasses {
    private paint;
    private empty;
    private none;
    private samples?;
    private glass?;
    private shapes;
    private made;
    private resolve?;
    private edges?;
    private seen?;
    private shown?;
    private owners?;
    private ownerLayout?;
    private glassLayout?;
    private device;
    private camera;
    private failed;
    /** `failed` hears of a program that cannot compile. Its material stays plain. */
    constructor(device: GPUDevice, camera: GPUBuffer, failed: (error: unknown) => void);
    /** How many passes asked for earlier are still compiling. */
    get compiling(): number;
    private later;
    private track;
    /** Give every entity whose programs are compiled to them. The first question
     * starts the missing work; until it is done an entity keeps its plain form. */
    settle(native: NativeMaterials | undefined, geometry: readonly PhysicalGeometry[]): SettledForms;
    private ready;
    /** Draw glass by itself, before the picture's own geometry. */
    veil(e: GPUCommandEncoder, { glass }: SettledForms, field: GPUBuffer, width: number, height: number): void;
    /** Draw deformed surfaces inside the picture's geometry pass. */
    shape(pass: GPURenderPassEncoder, { shapes }: SettledForms): void;
    /** After the geometry pass: native paint, then glass. The paint goes first,
     * while the depth still belongs to what stands behind a glass. Returns the
     * paint; one empty texel says there is none. */
    finish(e: GPUCommandEncoder, views: readonly GPUTextureView[], { native, glass }: SettledForms, field: GPUBuffer, width: number, height: number): GPUTextureView;
    private native;
    private releaseSamples;
    dispose(): void;
}
