import type { TextFrame } from '../../contracts/text-frame.ts';
import type { TextViewport } from './text-viewports.ts';
export type MainTextFrame = TextFrame & {
    nativeRows: string[];
    inkOrder?: 'rgb';
};
/** One page as rows of text, with the runs that are not in the default ink. */
export interface MainTextPage {
    frame: number;
    nativeRows: string[];
    inkRuns?: [start: number, end: number, color: number][];
    page?: {
        extent_px?: readonly [number, number];
    };
    /** Where a camera with a viewport of its own lies on the canvas, in fractions. */
    viewport?: TextViewport;
}
/** What a game or a tool can read and set on one World's renderer. */
export interface MainRendererController {
    /** The canvas of the main camera. */
    readonly canvas: HTMLCanvasElement | undefined;
    /** Rows of text on the page. Undefined follows the canvas height. */
    rows: number | undefined;
    /** Text, or the shaded surfaces behind it. */
    ascii: boolean;
    underlay: boolean;
    overlay: boolean;
    readonly paused: boolean;
    pause(paused: boolean): void;
    /** No page was published yet; pendingStage says what is awaited. */
    readonly pending: boolean;
    readonly pendingStage: string | undefined;
    readonly errors: readonly string[];
    /** The newest published page, by view. */
    readonly residentFrames: ReadonlyMap<number, {
        readonly frame: number;
        readonly glyphCount: number;
    }>;
    /** The page on screen, or the named frame if it is still held. */
    exportText(frame?: number): Promise<MainTextFrame[]>;
    /** For a page that shows the text as DOM: take the next pages, set
     * textVisible once they cover the canvas, and suspend to give it back. */
    displayText(): Promise<MainTextPage[]>;
    suspendText(): void;
    /** Adds a fault to `errors`, each one once. */
    fail(error: unknown): void;
    textVisible: boolean;
}
type Writable<T> = {
    -readonly [K in keyof T]: T[K];
};
/** The renderer's own side of the same object. */
export interface PageState extends Omit<Writable<MainRendererController>, 'errors' | 'residentFrames'> {
    errors: string[];
    residentFrames: Map<number, {
        frame: number;
        glyphCount: number;
    }>;
    onState(): void;
}
export declare function pageState(canvas?: HTMLCanvasElement): PageState;
export {};
