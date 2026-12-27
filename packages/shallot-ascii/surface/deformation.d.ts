import type { PhysicalGeometry } from './geometry.ts';
/** The engine's live pose rows; offsets hold firstJoint+1, firstWeight+1 and weightCount by entity. */
export interface PoseRows {
    offsets: Uint32Array;
    joints: Float32Array;
    weights: Float32Array;
    deltas: Float32Array;
}
type Source = {
    positions: Float32Array;
    indices: Uint32Array;
    revision: number;
    deformation?: ArrayBufferView;
};
/** One view's posed glTF sources. Morphs move the vertices, then joints, then the entity's own transform. */
export declare class Deformations {
    private readonly bindings;
    private readonly morphs;
    /** Once a frame. The engine clears an entity's row when it leaves the world, and its copy goes with it. */
    prune(rows: PoseRows | undefined): void;
    pose(eid: number, source: Source, rows: PoseRows | undefined): Partial<PhysicalGeometry> | undefined;
    private morph;
}
export {};
