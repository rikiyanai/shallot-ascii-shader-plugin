import type { Resource, World } from "../../engine";
import { Camera } from "./camera";
import { BaseColorPrepass, DepthPrepass, EntityPrepass, NormalPrepass } from "./targets";
import { type View, Views } from "./view";

/** A renderer that makes the final image of every canvas view in place of the
 * engine. A view that renders into a texture stays with the engine. While
 * `draw` is set, the whole frame relies on that split, so `draw` cannot hand a
 * canvas view back: it clears and covers `view.present` or leaves it empty. */
export interface PrimaryRenderer {
    draw?: (world: World, view: View, eid: number) => void;
}
export const PrimaryRenderer: Resource<PrimaryRenderer> = { create: () => ({}) };

export function primaryOwnsView(world: World, view: Pick<View, "canvas" | "context">): boolean {
    return !!world.resource(PrimaryRenderer).draw && !!view.canvas && !!view.context;
}

const prepasses = [DepthPrepass, NormalPrepass, BaseColorPrepass, EntityPrepass];
/** Whether nothing reads the engine's own draw list and shadow maps this frame.
 * A camera that asks for prepass pixels still needs them. */
export function primaryOwnsFrame(world: World): boolean {
    if (!world.resource(PrimaryRenderer).draw) return false;
    const active = world.storage(Camera).active;
    let owned = false;
    for (const [eid, view] of world.resource(Views)) {
        if (!active.get(eid)) continue;
        if (!primaryOwnsView(world, view) || prepasses.some((prepass) => world.has(eid, prepass))) return false;
        owned = true;
    }
    return owned;
}

/** Whether any camera needs the engine's color programs. One without a target
 * yet joins the first canvas. */
export function engineDrawsColor(world: World): boolean {
    if (!world.resource(PrimaryRenderer).draw) return true;
    const views = world.resource(Views);
    for (const eid of world.query([Camera])) {
        const view = views.get(eid);
        if (view && !primaryOwnsView(world, view)) return true;
    }
    return false;
}
