import type { MaterialSource } from '@dylanebert/shallot/standard/rendering';
type StandardColor = {
    diffuse?: readonly number[];
    alpha: number;
    unlit: boolean;
    blend: boolean;
};
export declare function standardPalette(source: MaterialSource | undefined, layout: {
    color: number;
    texture: number;
    unlit: number;
    blend: number;
}): (row: number) => StandardColor | undefined;
export {};
