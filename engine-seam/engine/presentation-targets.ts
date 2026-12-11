import type { World } from "../../engine";
import type { View } from "./view";
import type { PresentationTicket } from "./presentation-ticket";

/**
 * Per-canvas presentation tickets (perf-impl-120, examples managed presentation).
 *
 * A world becomes canvas-managed by its first `requestCanvasPresentationTicket`
 * call; until then BeginFrame keeps the world-level ticket path
 * (`presentation-ticket.ts`) unchanged, including the game's managed world and
 * every unmanaged world's automatic acquisition. In a canvas-managed world each
 * canvas context owns its own ticket, so two canvases never compete for one
 * world ticket, and stacked/viewport cameras on one canvas share its ticket.
 *
 * A canvas without a ticket is neither acquired nor presented (the browser keeps
 * showing its last presented texture). Its views still render: BeginFrame gives
 * them `targetlessPresentationTexture`, an engine-owned stand-in with the canvas
 * configuration and backing size, so cameras, scene data and new GPU jobs keep
 * running and can later earn a ticket (no no-ticket deadlock).
 *
 * Lifetime (perf-impl-124 T2): each cached stand-in remembers its creating
 * device and world. A call whose `world.gpu.device` differs from the creating
 * device destroys the old texture and creates the new one from the new device.
 * Each world registers one `onDispose` callback (guarded, so worlds without it
 * keep working) that destroys every stand-in that world created exactly once;
 * a later call on a live world creates a new texture.
 */
interface CanvasTicketState {
    next: number;
    pending: Map<GPUCanvasContext, PresentationTicket>;
}

const canvasStates = new WeakMap<object, CanvasTicketState>();

interface StandInEntry {
    texture: GPUTexture;
    device: GPUDevice;
    world: object;
}

const standIns = new WeakMap<GPUCanvasContext, StandInEntry>();
const worldStandIns = new WeakMap<object, Set<GPUCanvasContext>>();

/** Worlds without `onDispose` (the CPU fakes) keep working: registration is guarded. */
type MaybeDisposableWorld = World & { onDispose?: (fn: () => void) => void };

/** Request one acquisition of `context` in the next BeginFrame. */
export function requestCanvasPresentationTicket(
    world: World,
    context: GPUCanvasContext,
    reason = "content-change",
): PresentationTicket {
    let state = canvasStates.get(world);
    if (!state) {
        state = { next: 0, pending: new Map() };
        canvasStates.set(world, state);
    }
    const ticket = Object.freeze({ serial: ++state.next, reason });
    state.pending.set(context, ticket);
    return ticket;
}

/** True once the world has asked for per-canvas presentation. */
export function canvasPresentationManaged(world: World): boolean {
    return canvasStates.has(world);
}

/** Consume the ticket that authorizes acquiring `context` in this frame. */
export function takeCanvasPresentationTicket(
    world: World,
    context: GPUCanvasContext,
): PresentationTicket | undefined {
    const state = canvasStates.get(world);
    if (!state) return undefined;
    const ticket = state.pending.get(context);
    state.pending.delete(context);
    return ticket;
}

/** The engine-owned stand-in target of a canvas that is not acquired this frame. */
export function targetlessPresentationTexture(world: World, view: View): GPUTexture | undefined {
    const context = view.context;
    const canvas = view.canvas;
    const device = world.gpu.device;
    if (!context || !canvas || !device) return undefined;
    const configuration = context.getConfiguration();
    if (!configuration || canvas.width === 0 || canvas.height === 0) return undefined;
    let owned = worldStandIns.get(world);
    if (!owned) {
        owned = new Set();
        worldStandIns.set(world, owned);
        const maybeDisposable = world as MaybeDisposableWorld;
        if (typeof maybeDisposable.onDispose === "function") {
            const contexts = owned;
            maybeDisposable.onDispose(() => {
                for (const cached of contexts) {
                    const entry = standIns.get(cached);
                    if (entry && entry.world === world) {
                        entry.texture.destroy();
                        standIns.delete(cached);
                    }
                }
                contexts.clear();
            });
        }
    }
    owned.add(context);
    let entry = standIns.get(context);
    // perf-impl-126: a NEW world reusing this context takes over its stand-in;
    // the old world gives it up, so the old world's disposal cannot destroy the
    // texture the new world is rendering into.
    if (entry && entry.world !== world) {
        worldStandIns.get(entry.world)?.delete(context);
        entry.world = world;
    }
    if (
        !entry ||
        entry.device !== device ||
        entry.texture.width !== canvas.width ||
        entry.texture.height !== canvas.height ||
        entry.texture.format !== configuration.format
    ) {
        entry?.texture.destroy();
        entry = {
            texture: device.createTexture({
                label: "targetless canvas stand-in",
                size: [canvas.width, canvas.height],
                format: configuration.format,
                usage:
                    (configuration.usage ?? GPUTextureUsage.RENDER_ATTACHMENT) |
                    GPUTextureUsage.RENDER_ATTACHMENT |
                    GPUTextureUsage.TEXTURE_BINDING |
                    GPUTextureUsage.COPY_SRC |
                    GPUTextureUsage.COPY_DST,
            }),
            device,
            world,
        };
        standIns.set(context, entry);
    }
    return entry.texture;
}
