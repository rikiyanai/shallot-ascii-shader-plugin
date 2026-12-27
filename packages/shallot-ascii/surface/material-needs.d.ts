import { type World } from '@dylanebert/shallot';
import type { Faces } from './geometry.ts';
/** The constant colour of an entity's surface; null when it shows nothing at
 * all. The colour component overrides the material's colour as a unit, before
 * vertex and image multiplication. */
export declare function standardPaint(world: World): (id: number) => {
    diffuse?: readonly number[];
    alpha: number;
    unlit: boolean;
    blend: boolean;
} | {
    diffuse: number[];
    unlit: boolean;
} | null | undefined;
/** The sides of an entity's surface that its material shows. */
export declare function materialFaces(world: World): (id: number) => Faces | undefined;
/** Whether an entity's mesh stays as it is: its material has no vertex program,
 * and neither the material nor the instance reserves room for one. */
export declare function rigidMeshes(world: World): (id: number) => boolean;
/** glass: light passes through, so the surface behind keeps its own drawing. */
export interface MaterialNeed {
    glass: boolean;
    unlit: boolean;
}
/** What one constant diffuse colour cannot say about an entity's material.
 * A metal's diffuse part is its colour times (1 - metallic). Up to one half,
 * that part still carries most of the light, so the flat colour tells the
 * look; past one half, reflection does and the engine's program is needed. A blended surface with no light on it, such as smoke, is a flat
 * colour patch and keeps its own form: only a lit skin shows as glass. */
export declare function materialNeeds(world: World): (id: number) => MaterialNeed | undefined;
