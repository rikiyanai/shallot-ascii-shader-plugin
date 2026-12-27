import type { MainRendererController } from './controller.ts';
import { type Ink } from './text-sheets.ts';
/** One World's page as text in the document. */
export interface TextPage {
    /** Text in the document (the default), or the same page on the canvas. */
    readonly enabled: boolean;
    /** Whether the page is held for a person who selects text. The game goes on. */
    readonly selecting: boolean;
    /** Whether the text covers the canvas now. */
    readonly visible: boolean;
    /** The main camera's text. Undefined without a document. */
    readonly element: HTMLPreElement | undefined;
    /** The text of each camera with a viewport of its own. */
    readonly insets: readonly HTMLPreElement[];
    /** For meters and tests: serial of the page shown, pages shown, nodes in the last one, held for a selection. */
    readonly status: {
        readonly frame: number;
        readonly pages: number;
        readonly nodes: number;
        readonly held: boolean;
    };
    enable(on: boolean): void;
    /** Lets the pointer select text instead of playing. Does nothing while the text is not visible. */
    select(on: boolean): void;
    /** Calls `changed` now and at every change. Returns the function that ends it. */
    onSelect(changed: (selecting: boolean) => void): () => void;
}
/** Shows the pages of one renderer over that renderer's own canvas. It gives
 * the canvas back whenever the text is off, and holds still while text is selected. */
export declare class SelectablePage implements TextPage {
    enabled: boolean;
    selecting: boolean;
    element: HTMLPreElement | undefined;
    readonly insets: HTMLPreElement[];
    readonly status: {
        frame: number;
        pages: number;
        nodes: number;
        held: boolean;
    };
    private readonly listeners;
    private ink;
    private style?;
    private main?;
    private layout?;
    private attached?;
    /** The canvas that the text lies on now. */
    private canvas?;
    /** That canvas's own opacity, while the text covers it. */
    private opacity?;
    private reading;
    get visible(): boolean;
    open(options: {
        enabled: boolean;
        ink?: Ink;
        signal: AbortSignal;
    }): void;
    close(): void;
    enable(on: boolean): void;
    onSelect(changed: (selecting: boolean) => void): () => void;
    select(on: boolean): void;
    /** Once per browser frame: shows the newest page of `main`, the World's renderer now. */
    present(main: MainRendererController | undefined): void;
    private pages;
    /** Whether the person's selection lies in this World's text. */
    private chosen;
    private wanted;
    /** A World can move its picture to another canvas. The text goes with it. */
    private attach;
    private detach;
    /** Gives the picture back to the canvas. */
    private reveal;
    /** Each camera with a viewport has its own native page, placed on the canvas and not in the main camera's rows. */
    private showInsets;
}
