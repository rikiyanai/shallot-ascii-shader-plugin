import { type Plugin } from '@dylanebert/shallot/app';
import { type MainRendererOptions } from './world/world-renderer.ts';
/** Draw every canvas camera of a World as text. One plugin can serve several
 * Worlds; each has its own renderer, found through the MainRenderer resource. */
export declare function mainRenderer(options?: MainRendererOptions): Plugin;
