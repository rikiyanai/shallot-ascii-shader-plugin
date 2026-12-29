import { type World } from '@dylanebert/shallot';
import { type MainRendererController } from '../page/controller.ts';
export interface MainRendererUiHooks {
    /** Style a panel that MAIN adds to the page. */
    applyAppearance?(panel: HTMLElement): void;
}
export interface MainRendererOptions {
    /** Start with text (the default) or with the shaded surfaces behind it. */
    ascii?: boolean;
    /** Rows of text. By default the canvas height decides. */
    rows?: number;
    /** Add a panel with display settings to the page. On by default. */
    controls?: boolean;
    /** Also publish text for texture cameras, for native hosts without a DOM canvas. */
    offscreen?: boolean;
    ui?: MainRendererUiHooks;
}
/** Edges that a mesh's author marked, by mesh. They must list its own triangles. */
export type DirectionalSource = {
    indices: Uint32Array;
    edges: Uint32Array;
    verified?: Uint32Array;
};
export declare const FeatureLines: {
    create: () => {
        directions: Map<number, DirectionalSource>;
    };
};
/** The renderer of this World's main camera, while that camera draws on a canvas. */
export declare const MainRenderer: {
    create: () => {
        controller: MainRendererController | undefined;
    };
};
export declare class WorldRenderer {
    private readonly world;
    private readonly options;
    /** By camera. A closed one stays until its camera ends or draws again. */
    private readonly pages;
    private readonly deformations;
    private readonly sources;
    /** Cameras that share a canvas, until the last of them is recorded. */
    private readonly stacks;
    private readonly insets;
    private readonly picture;
    private primary?;
    private controls?;
    private serial;
    constructor(world: World, options: MainRendererOptions);
    /** Before the engine sizes this frame's views. */
    beginFrame(): void;
    dispose(): void;
    private close;
    /** Keep the programs and the uploaded meshes, which take long to make, and drop
     * the picture: the camera may come back somewhere else. */
    private rest;
    /** The main camera is the one with the lowest number among those that have a
     * canvas page now, so the order of drawing does not matter. */
    private choose;
    private page;
    private draw;
    /** Everything that one camera sees. */
    private scene;
    /** The materials that draw their own program, prepared for this camera. */
    private native;
    private failed;
}
