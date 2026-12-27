import { ClearChangeMarksSystem } from '@dylanebert/shallot/app';
import { PrepareViewsSystem } from '@dylanebert/shallot/rendering';
import { pagePrograms } from './page/physical-frame.js';
import { WorldRenderer } from './world/world-renderer.js';
/** Draw every canvas camera of a World as text. One plugin can serve several
 * Worlds; each has its own renderer, found through the MainRenderer resource. */
export function mainRenderer(options = {}) {
    const renderers = new WeakMap();
    return { name: 'MAIN', gpu: {},
        systems: [{ name: 'MainResolution', group: 'draw', first: true, before: [PrepareViewsSystem, ClearChangeMarksSystem], update(world) { renderers.get(world)?.beginFrame(); } }],
        warm: world => pagePrograms(world.gpu.device).ready,
        initialize(world) { renderers.set(world, new WorldRenderer(world, options)); },
        dispose(world) { renderers.get(world)?.dispose(); renderers.delete(world); } };
}
