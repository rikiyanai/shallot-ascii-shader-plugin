/** The text renderer as a Shallot plugin. It adds no controls for touch:
 *   setDefaultPlugins([...DEFAULT_PLUGINS, mainRenderer({ controls: false })]);
 */
export { mainRenderer } from './plugin.ts';
export { SelectableText, selectableText, type SelectableTextOptions } from './selectable-text.ts';
export type { TextPage } from './page/selectable-page.ts';
export { FeatureLines, MainRenderer, type DirectionalSource, type MainRendererOptions, type MainRendererUiHooks, } from './world/world-renderer.ts';
export type { MainRendererController, MainTextFrame, MainTextPage } from './page/controller.ts';
export { LiquidMeshes, SurfacePaint } from './surface/surface-paint.ts';
export { TextGauge, TextPoints } from './ink/text-details.ts';
export { CameraLocators } from './page/text-viewports.ts';
export { cellMatrix, type CellMatrix } from './world/cell-matrix.ts';
export { plainText, type PresentationMode, type TextFrame } from '../contracts/text-frame.ts';
