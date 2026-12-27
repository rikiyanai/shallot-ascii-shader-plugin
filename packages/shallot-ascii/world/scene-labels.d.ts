import { type World } from '@dylanebert/shallot';
import type { NativeLabel } from '../ink/text-details.ts';
export interface SceneLabels {
    labels: NativeLabel[];
    /** Entities whose place on the page a label took: their form is not drawn. */
    written: ReadonlySet<number>;
}
/** `text` is off while the page shows shaded surfaces, where a gauge keeps its form. */
export declare function sceneLabels(world: World, camera: number, view: {
    width: number;
    height: number;
    inset: boolean;
}, clip: Float32Array, shown: (id: number) => boolean, { ascii, text }: {
    ascii: boolean;
    text: boolean;
}): SceneLabels;
