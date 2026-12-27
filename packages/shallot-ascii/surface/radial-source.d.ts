export declare const radialFlag = 8;
export declare function hasCircularRim(p: Float32Array, indices: Uint32Array, box: Float32Array): boolean;
export declare const closedRoundFlag = 128;
/** Set beside closedRoundFlag where the round is glass: what stands behind it
 * is drawn between its two sides. */
export declare const clearRoundFlag = 256;
/** Source text of the test for a closed round. A box carries the same bit
 * beside its own. */
export declare const closedRoundTest: (traits: string) => string;
export declare function closedRound(p: Float32Array, ids: Uint32Array, b: Float32Array): boolean;
export declare const boxFlag: number;
export declare function closedShell(p: Float32Array, ids: Uint32Array, b: Float32Array): number;
/** Whether a source carries the closed round certificate, asked before its
 * upload. One answer is kept for each revision of the source. */
export declare function isClosedRound(p: Float32Array, ids: Uint32Array, revision?: number): boolean;
