import { type World } from '@dylanebert/shallot';
export interface DrawableSource {
    readonly eid: number;
    readonly mesh: number;
    readonly worldFromSource: Float32Array;
}
/** One World's sources. Their order is the order in which they appeared:
 * where two surfaces lie in one plane, the first one drawn stays. */
export declare class DrawableSources {
    private readonly world;
    private readonly members;
    private readonly pose;
    private readonly stops;
    constructor(world: World);
    /** Once a frame, before the engine clears its marks. Several ticks can move an
     * entity and put it back: the engine still blends that move, so read it again. */
    beginFrame(): void;
    private drop;
    dispose(): void;
    read(): Iterable<DrawableSource>;
}
