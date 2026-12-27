import type { PageState } from '../page/controller.ts';
import type { CellMatrix } from './cell-matrix.ts';
export declare function mountDisplayControls(state: PageState, matrix: CellMatrix, applyAppearance?: (panel: HTMLElement) => void): {
    refresh: () => void;
    dispose(): void;
};
