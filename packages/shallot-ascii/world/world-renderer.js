// MAIN in one World: reads the scene, keeps one page for each camera, and
// makes the final image of every canvas view.
import { MeshMaterial, Materials, Sprite } from '@dylanebert/shallot';
import { visitLineSources } from '@dylanebert/shallot/extras';
import { Opening } from '@dylanebert/shallot/app';
import { Meshes } from '@dylanebert/shallot/mesh';
import { GlobalTransform } from '@dylanebert/shallot/transform';
import { Anchor, Billboard, Camera, compilePaintDisplay, DEPTH_FORMAT, PrimaryRenderer, RenderContext, renderFrameKey, renderLayers, Views } from '@dylanebert/shallot/rendering';
import { drawMaterialReceivers, materialReceiverWork, POSED_BY_CALLER, prepareMaterialReceivers } from '@dylanebert/shallot/standard/rendering';
import { handoffBootstrap } from '../../shallot-loading/bootstrap.js';
import { PhysicalFrame } from '../page/physical-frame.js';
import { cellMatrix } from './cell-matrix.js';
import { pageState } from '../page/controller.js';
import { Deformations } from '../surface/deformation.js';
import { mountDisplayControls } from './display-controls.js';
import { DrawableSources } from './drawable-sources.js';
import { physicalOwner } from '../surface/geometry.js';
import { materialFaces, materialNeeds, rigidMeshes, standardPaint } from '../surface/material-needs.js';
import { glassKind } from '../surface/native-materials.js';
import { firstPicture, openingGate } from './opening.js';
import { sceneLabels } from './scene-labels.js';
import { sceneLight } from './scene-lights.js';
import { LiquidMeshes, sampleSize, SurfacePaint } from '../surface/surface-paint.js';
import { linePaths, screenQuad, TextPoints } from '../ink/text-details.js';
import { attachTextViewports } from '../page/text-viewports.js';
export const FeatureLines = { create: () => ({ directions: new Map() }) };
/** The renderer of this World's main camera, while that camera draws on a canvas. */
export const MainRenderer = { create: () => ({ controller: undefined }) };
const emptyPositions = new Float32Array(0), emptyIndices = new Uint32Array(0);
export class WorldRenderer {
    world;
    options;
    /** By camera. A closed one stays until its camera ends or draws again. */
    pages = new Map();
    deformations = new Deformations();
    sources;
    /** Cameras that share a canvas, until the last of them is recorded. */
    stacks = new Map();
    insets = new Map();
    picture;
    primary;
    controls;
    serial = 0;
    constructor(world, options) {
        this.world = world;
        this.options = options;
        cellMatrix(world).start(options.rows);
        this.sources = new DrawableSources(world);
        this.picture = firstPicture(world.signal, () => this.primary?.reader.errors ?? []);
        world.resource(Opening).first = this.picture.wait;
        world.resource(PrimaryRenderer).textures = !!options.offscreen;
        world.resource(PrimaryRenderer).draw = (_world, view, eid) => {
            // The engine stops drawing after an error. The page then stands still, so it must say why.
            try {
                this.draw(view, eid);
            }
            catch (error) {
                this.failed(error);
                throw error;
            }
        };
    }
    /** Before the engine sizes this frame's views. */
    beginFrame() {
        const { world, pages } = this, views = world.resource(Views);
        this.sources.beginFrame();
        this.insets.clear();
        this.stacks.clear();
        for (const [eid, page] of pages) {
            if (world.ref(eid) !== page.camera || !world.has(eid, Camera)) {
                this.close(page);
                pages.delete(eid);
            }
            else if (views.get(eid) !== page.view)
                this.close(page);
            else if (!world.storage(Camera).active.get(eid))
                this.rest(page);
        }
        this.choose();
        cellMatrix(world).apply(world);
    }
    dispose() {
        const { world } = this;
        this.sources.dispose();
        cellMatrix(world).release(world);
        world.resource(PrimaryRenderer).draw = undefined;
        world.resource(PrimaryRenderer).textures = undefined;
        world.resource(MainRenderer).controller = undefined;
        for (const page of this.pages.values())
            this.close(page);
        this.pages.clear();
        this.insets.clear();
        this.stacks.clear();
        this.choose();
    }
    close({ life, frame }) { if (!life.signal.aborted) {
        life.abort();
        frame.dispose();
    } }
    /** Keep the programs and the uploaded meshes, which take long to make, and drop
     * the picture: the camera may come back somewhere else. */
    rest(page) {
        const { life, frame, reader } = page;
        if (page.resting || life.signal.aborted)
            return;
        page.resting = true;
        frame.release();
        reader.suspendText();
        reader.residentFrames.clear();
        Object.assign(reader, { pending: true, pendingStage: 'Drawing geometry' });
    }
    /** The main camera is the one with the lowest number among those that have a
     * canvas page now, so the order of drawing does not matter. */
    choose() {
        let main, first = Infinity;
        for (const [eid, page] of this.pages)
            if (eid < first && !page.inset && !page.resting && !page.life.signal.aborted) {
                main = page;
                first = eid;
            }
        if (main === this.primary)
            return;
        const { world, options } = this;
        this.primary = main;
        world.resource(MainRenderer).controller = main?.reader;
        this.controls?.dispose();
        this.controls = main?.reader.canvas && options.controls !== false ? mountDisplayControls(main.reader, cellMatrix(world), options.ui?.applyAppearance) : undefined;
    }
    page(owner, view) {
        const { world } = this, inset = !!view.viewport, known = this.pages.get(owner);
        if (known?.view === view && known.inset === inset && !known.life.signal.aborted) {
            if (known.resting) {
                known.resting = false;
                this.choose();
            }
            return known;
        }
        if (known)
            this.close(known);
        const canvas = view.canvas ?? undefined, reader = pageState(canvas), life = new AbortController();
        // The same camera on another canvas looks as it did. Rows belong to the World.
        const { ascii, underlay, overlay, paused } = known?.reader ?? { ...reader, ascii: this.options.ascii ?? true };
        Object.assign(reader, { ascii, underlay, overlay, paused });
        cellMatrix(world).bind(reader);
        const frame = new PhysicalFrame(world.gpu.device, navigator.gpu.getPreferredCanvasFormat(), reader), page = { camera: world.ref(owner), view, inset, frame, reader, life, resting: false };
        this.pages.set(owner, page);
        // The loading page stays until the first materials have their programs.
        // The text layer writes a page in the next browser frame, before this callback.
        const show = () => { if (!life.signal.aborted) {
            if (canvas)
                handoffBootstrap(canvas);
            this.picture.seen();
        } };
        const open = openingGate(() => { if (typeof requestAnimationFrame === 'function')
            requestAnimationFrame(show);
        else
            queueMicrotask(show); }, () => frame.compiling > 0 || materialReceiverWork(world).compiling > 0, undefined, { fonts: canvas?.ownerDocument?.fonts, signal: life.signal });
        reader.onState = () => { this.controls?.refresh(); if (!reader.pending)
            open(); };
        if (!inset)
            attachTextViewports(reader, this.insets);
        this.choose();
        return page;
    }
    draw(view, eid) {
        // A canvas without room has no texture this frame.
        if ((!view.canvas && !(this.options.offscreen && view.texture)) || !view.present)
            return;
        const { world } = this, camera = world.resource(renderFrameKey);
        const target = view.canvas ?? view.texture;
        const stack = !view.viewport && camera.presentingViews.length > 1 ?
            camera.presentingViews.filter(v => (v.canvas ?? v.texture) === target && !v.viewport) : undefined;
        const base = stack?.[0] ?? view, owner = stack?.length ? camera.presentingEids[camera.presentingViews.indexOf(base)] : eid;
        const { frame, reader } = this.page(owner, base), above = owner !== eid && this.pages.get(eid);
        if (above) {
            this.rest(above);
            this.choose();
        }
        if (view.viewport) {
            const { x, y, width, height } = view.viewport, w = target.width, h = target.height, main = this.primary?.reader;
            if (!width || !height || !w || !h)
                return;
            if (main && this.primary && (this.primary.view.canvas ?? this.primary.view.texture) === target) {
                this.insets.set(eid, { reader, rect: { x: x / w, y: y / h, width: width / w, height: height / h } });
                const { ascii, overlay, underlay, paused } = main;
                Object.assign(reader, { ascii, overlay, underlay, paused });
            }
            else
                reader.suspendText(); // Nobody reads its text now.
        }
        let input = this.scene(view, eid, reader), layers;
        if (stack && stack.length > 1) {
            let shared = this.stacks.get(target);
            if (!shared)
                this.stacks.set(target, shared = new Map());
            shared.set(view.slot, input);
            if (shared.size !== stack.length)
                return;
            // The cameras may be recorded in entity order. Present in camera order.
            const ordered = stack.map(v => shared.get(v.slot));
            input = ordered[0];
            layers = ordered.slice(1);
        }
        const complete = frame.encode({ ...input, layers, encoder: world.frameEncoder(), target: view.present, engineFrame: ++this.serial });
        // Shallot submits the encoder synchronously before this microtask. Map
        // the page's own copy without fencing unrelated work on the whole queue.
        queueMicrotask(complete);
    }
    /** Everything that one camera sees. */
    scene(view, eid, reader) {
        const { world, deformations } = this, { width, height, slot } = view, camera = world.resource(renderFrameKey);
        const clip = camera.clipFromWorlds[slot], inverse = camera.worldFromClips[slot];
        const { translation } = world.storage(GlobalTransform);
        // Orthographic projections have constant W. Read the camera pose directly.
        const eye = inverse[11] ? [inverse[8] / inverse[11], inverse[9] / inverse[11], inverse[10] / inverse[11]] :
            [translation.x.get(eid), translation.y.get(eid), translation.z.get(eid)];
        const mask = renderLayers(world, eid), shown = (id) => !!(renderLayers(world, id) & mask);
        const geometry = [], painted = new Map();
        const { labels, written } = sceneLabels(world, eid, { width, height, inset: !!view.viewport }, clip, shown, { ascii: reader.ascii, text: reader.ascii && !reader.underlay && !reader.overlay });
        visitLineSources(world, mask, (id, state, count, stride, pose) => {
            const lines = linePaths(state, count, stride, id ? ~0 : mask);
            if (lines.length)
                geometry.push({ ...physicalOwner(0xfffffff0, id), positions: emptyPositions, indices: emptyIndices,
                    lines, revision: state.revision, worldFromSource: pose });
        });
        const meshes = world.resource(Meshes), poses = meshes.deformation, { directions } = world.resource(FeatureLines);
        const paint = world.resource(SurfacePaint), liquids = world.resource(LiquidMeshes), sprites = world.storage(Sprite);
        const pigment = standardPaint(world), needs = materialNeeds(world), faces = materialFaces(world), rigid = rigidMeshes(world);
        deformations.prune(poses);
        for (const { eid: id, mesh: handle, worldFromSource } of this.sources.read()) {
            if (written.has(id) || !shown(id))
                continue;
            const sprite = world.has(id, Sprite);
            let model = worldFromSource;
            if (sprite) {
                if (sprites.opacity.get(id) <= 0)
                    continue;
                if (sprites.billboard.get(id) === Billboard.Screen) {
                    const anchor = world.has(id, Anchor) ? world.storage(Anchor).offset : undefined;
                    model = screenQuad(model, inverse, sprites.size.x.get(id), sprites.size.y.get(id), anchor?.x.get(id), anchor?.y.get(id));
                }
            }
            const tint = pigment(id);
            if (tint === null)
                continue;
            const mesh = meshes.get(handle), source = mesh?.sourceGeometry;
            const colors = !!mesh?.streams?.color, unlit = tint?.unlit && !colors;
            if (!source) {
                // A mesh that a compute program writes has its triangles on the GPU only.
                if (!mesh?.position || !mesh.quant || !mesh.indirectIndexCount)
                    throw Error(`MAIN cannot read the triangles of mesh ${handle}, entity ${id}. Its producer must publish an indirect index count`);
                const root = world.gpu.root;
                geometry.push({ ...physicalOwner(handle, id), worldFromSource: model, diffuse: tint?.diffuse, unlit,
                    positions: emptyPositions, indices: emptyIndices, revision: 0, indexed: {
                        positions: root.unwrap(mesh.position), quant: root.unwrap(mesh.quant), indices: root.unwrap(mesh.indices),
                        counts: mesh.indirectIndexCount.buffer, countOffset: mesh.indirectIndexCount.offset ?? 0,
                        indexBase: mesh.indexBase, capacity: mesh.indexCount
                    } });
                continue;
            }
            const atlas = directions.get(handle);
            if (atlas && atlas.verified !== source.indices) {
                if (atlas.indices.length !== source.indices.length || atlas.indices.some((v, i) => v !== source.indices[i]))
                    throw Error('Directional edge index mismatch');
                atlas.verified = source.indices;
            }
            const pose = deformations.pose(id, source, poses);
            // Directional edges describe a rigid source, so a posed one draws from its own surface.
            // A source that declares its paint keeps it. Vertex colours and every
            // other material the constant above cannot carry draw their own program.
            const albedo = paint.get(handle), liquid = liquids.has(handle);
            const need = albedo || liquid ? undefined : needs(id) ?? (colors ? { glass: false, unlit: false } : undefined);
            const form = { ...source, ...pose, rigid: rigid(id), surface: liquid ? 'liquid' : undefined, albedo, diffuse: tint?.diffuse, unlit, directionalEdges: pose ? undefined : atlas?.edges,
                ...physicalOwner(handle, id), worldFromSource: model, faces: sprite ? undefined : faces(id) };
            if (need)
                painted.set(id, { form, unlit: need.unlit, kind: (need.glass ? glassKind : 0) | (form.weightedSkin || form.morphed ? POSED_BY_CALLER : 0) });
            geometry.push(form);
        }
        return { geometry, native: this.native(view, eid, eye, painted, reader), ...sceneLight(world, eid, shown), labels, points: world.resource(TextPoints).source?.() ?? undefined,
            pose: { eye }, width, height, targetWidth: width, targetHeight: height, clipFromWorld: clip, worldFromClip: inverse };
    }
    /** The materials that draw their own program, prepared for this camera. */
    native(view, eid, eye, painted, reader) {
        const { world } = this, { slot } = view, { translation } = world.storage(GlobalTransform);
        const reach = (id) => (translation.x.get(id) - eye[0]) ** 2 + (translation.y.get(id) - eye[1]) ** 2 + (translation.z.get(id) - eye[2]) ** 2;
        // Also without such an entity, so that the last ones leave the engine's groups.
        const receivers = prepareMaterialReceivers(world, slot, [view.width / sampleSize[0], view.height / sampleSize[1]], [...painted.keys()], [...painted.values()].map(paint => paint.kind), reach);
        for (const error of materialReceiverWork(world).errors.splice(0))
            reader.fail(error);
        if (!painted.size)
            return;
        const format = world.resource(RenderContext).format;
        return { format, depthFormat: DEPTH_FORMAT, receivers, plain: painted, draw: (pass, ready) => drawMaterialReceivers(world, eid, view, pass, ready),
            compileDisplay: () => compilePaintDisplay(world, format), display: (show, encoder, input, output) => show(encoder, eid, slot, input, output) };
    }
    failed(error) {
        this.primary?.reader.fail(error);
        globalThis.__shallotBootstrap?.fail(error);
    }
}
