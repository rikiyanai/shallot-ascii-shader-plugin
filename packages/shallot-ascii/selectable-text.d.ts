import type { Plugin } from '@dylanebert/shallot/app';
import { type TextPage } from './page/selectable-page.ts';
export interface SelectableTextOptions {
    /** Start with the text in the document. On by default. */
    enabled?: boolean;
    /** The CSS colour for a coloured character, 0xRRGGBB. By default that same colour. */
    ink?: (rgb: number) => string;
}
/** This World's text page. Without the selectableText plugin it stays empty, and `select` does nothing. */
export declare const SelectableText: {
    create: () => TextPage;
};
/** Show the page that mainRenderer() draws as text in the document, over the
 * World's own canvas, so that a person can select and copy it. */
export declare function selectableText({ enabled, ink }?: SelectableTextOptions): Plugin;
