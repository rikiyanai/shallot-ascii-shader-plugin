/**
 * Loads the text font now and says so on the page when that takes long or
 * fails. Until the font is there the browser draws nothing, then a substitute
 * whose letters have other widths, so the picture is blank or distorted.
 * The notice lies above every loading page and leaves with the World.
 */
export declare function explainTextFont(document: Document, font: string, signal: AbortSignal, patience?: number): void;
