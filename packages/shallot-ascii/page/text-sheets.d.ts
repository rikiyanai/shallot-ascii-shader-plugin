import { type TextCharacter } from '../../contracts/text-frame.ts';
import type { MainTextPage } from './controller.ts';
/** The CSS colour to write for 0xRRGGBB. */
export type Ink = (rgb: number) => string;
/** A page as rows with colour runs, or a full export with its characters. */
type Page = MainTextPage & {
    readonly chars?: readonly TextCharacter[];
    readonly inkOrder?: 'rgb';
};
/** Shows `frame` in `page` and returns the number of its nodes. */
export declare function turnPage(page: HTMLPreElement, frame: Page, ink: Ink): number;
export {};
