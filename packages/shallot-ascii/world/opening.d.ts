/** Opens the page once nothing is awaited, or `limit` milliseconds after the
 * first page that could have opened it. A program that never becomes ready
 * must not keep the loading page up. Call it at every published page.
 * Text stays invisible while its font loads, so fonts come first, up to
 * `fontLimit`; by then the browser draws a substitute. A font that fails also
 * ends the wait. `signal` ends the gate: a closed World never opens a page. */
export declare function openingGate(open: () => void, waiting: () => boolean, limit?: number, { fonts, fontLimit, signal }?: {
    fonts?: Pick<FontFaceSet, 'status' | 'ready'>;
    fontLimit?: number;
    signal?: AbortSignal;
}): () => void;
/** The first picture of one World. `wait` starts at the hand-off from the
 * loading screen; without a picture by `limit` it reports what is known. */
export declare function firstPicture(signal: AbortSignal, faults: () => readonly string[], limit?: number): {
    seen: () => void;
    wait(report: (error: unknown) => void): Promise<void>;
};
