import type { TextViewport } from './text-viewports.ts';
export declare function sheetLayout(canvas: HTMLCanvasElement, signal: AbortSignal): {
    remove(node: HTMLPreElement): void;
    place(node: HTMLPreElement, w: number, h: number, view?: TextViewport): void;
};
