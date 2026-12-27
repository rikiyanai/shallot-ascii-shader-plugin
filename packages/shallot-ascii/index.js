/** The text renderer as a Shallot plugin. It adds no controls for touch:
 *   setDefaultPlugins([...DEFAULT_PLUGINS, mainRenderer({ controls: false })]);
 */
export { mainRenderer } from './plugin.js';
export { SelectableText, selectableText } from './selectable-text.js';
export { FeatureLines, MainRenderer, } from './world/world-renderer.js';
export { LiquidMeshes, SurfacePaint } from './surface/surface-paint.js';
export { TextGauge, TextPoints } from './ink/text-details.js';
export { CameraLocators } from './page/text-viewports.js';
export { cellMatrix } from './world/cell-matrix.js';
export { plainText } from '../contracts/text-frame.js';
