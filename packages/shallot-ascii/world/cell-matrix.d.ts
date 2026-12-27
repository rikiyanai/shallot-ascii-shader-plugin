import type { World } from '@dylanebert/shallot/ecs';
export declare class CellMatrix {
    minimumRows: number;
    maxRows: number;
    rows: number | undefined;
    constructor();
    /** The rows a game starts with. The page address goes first. */
    start(rows?: number): void;
    bind(control: object): void;
    setMinimumRows(n: number): void;
    /** Cameras whose Resolution is set here, with the one they had before. */
    private pinned;
    /** Give every camera the pixels that the wanted rows need on its own canvas.
     * Must run before the engine sizes the views, in PrepareViewsSystem. */
    apply(world: World): void;
    private unpin;
    /** Give every camera back the Resolution it had. */
    release(world: World): void;
    control(): HTMLLabelElement;
}
export declare function cellMatrix(world: object): CellMatrix;
