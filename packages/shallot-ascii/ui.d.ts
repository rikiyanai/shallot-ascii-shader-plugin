/** Optional appearance for the panel that MAIN adds to a page, with the shared
 * touch controls. A game with its own HUD passes `{ controls: false }` instead.
 */
import { applyMobileUiAppearance, supportsTouchControls } from '../shallot-touch/controls.ts';
import type { MainRendererUiHooks } from './world/world-renderer.ts';
export { applyMobileUiAppearance, supportsTouchControls };
export declare function touchUiHooks(): MainRendererUiHooks;
