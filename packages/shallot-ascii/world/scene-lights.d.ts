import { type World } from '@dylanebert/shallot';
export interface SceneLight {
    light?: number[];
    casts: boolean;
    fog?: number[];
    lighting: Float32Array;
}
/** `shown` says whether the camera sees an entity's layers. */
export declare function sceneLight(world: World, camera: number, shown: (id: number) => boolean): SceneLight;
