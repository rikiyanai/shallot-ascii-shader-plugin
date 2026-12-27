export declare const glyphs: {
    text: string;
    advance: number;
    points: number[][];
}[];
export declare const indices: Map<string, number>;
export declare const fontHash: string;
export declare const rowTransitionOffset: number;
export declare const chordOffset: number;
export declare const runOffset: number;
export declare function masks(): Uint32Array<ArrayBuffer>;
export declare const id: (s: string) => string;
