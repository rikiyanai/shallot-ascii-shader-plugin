import type { Resource, World } from "../../engine";
import { Camera } from "./camera";
import { BaseColorPrepass, DepthPrepass, EntityPrepass, NormalPrepass } from "./targets";
import { type View, Views } from "./view";

/** A renderer that makes the final image of every canvas view in place of the
 * engine. Texture views stay with the engine unless explicitly claimed. While
 * `draw` is set, the whole frame relies on that split, so `draw` cannot hand a
 * canvas view back: it clears and covers `view.present` or leaves it empty. */
export interface PrimaryRenderer {
    draw?: (world: World, view: View, eid: number) => void;
    /** Native presenters consume a texture camera's exported text without a canvas. */
    textures?: boolean;
}
export const PrimaryRenderer: Resource<PrimaryRenderer> = { create: () => ({}) };

export function primaryOwnsView(world: World, view: Pick<View, "canvas" | "context"> & Partial<Pick<View,"texture">>): boolean {
    const primary=world.resource(PrimaryRenderer);
    return !!primary.draw && (!!view.canvas && !!view.context || !!primary.textures && !!view.texture);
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
