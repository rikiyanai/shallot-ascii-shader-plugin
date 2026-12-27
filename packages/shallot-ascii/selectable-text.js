import { SelectablePage } from './page/selectable-page.js';
import { MainRenderer } from './world/world-renderer.js';
/** This World's text page. Without the selectableText plugin it stays empty, and `select` does nothing. */
export const SelectableText = { create: () => new SelectablePage() };
/** Show the page that mainRenderer() draws as text in the document, over the
 * World's own canvas, so that a person can select and copy it. */
export function selectableText({ enabled = true, ink } = {}) {
    return { name: 'MAIN selectable text', initialize(world) {
            if (typeof document === 'undefined')
                return;
            const page = world.resource(SelectableText);
            page.open({ enabled, ink, signal: world.signal });
            // GPU readbacks can end in groups. Show at most one page per browser frame.
            const show = () => { tick = requestAnimationFrame(show); page.present(world.resource(MainRenderer).controller); };
            let tick = requestAnimationFrame(show);
            world.onDispose(() => { cancelAnimationFrame(tick); page.close(); });
        } };
}
