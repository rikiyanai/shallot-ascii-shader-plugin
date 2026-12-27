import { placeDetails } from '../ink/text-details.js';
import { depthPerPixel, relatedViews } from '../surface/projection.js';
import { Geometry, pictureFormats } from '../surface/geometry.js';
import { NativeMaterialPasses } from '../surface/native-materials.js';
import { buildInk, display, masks, glyphs, indices, fontHash } from '../ink/ink.js';
import { pageState } from './controller.js';
import { isDefaultTextInk } from '../../contracts/text-frame.js';
import { nativeSpacePlan } from '../../contracts/native-whitespace.js';
const storage = 0x88; // STORAGE|COPY_DST, as a number: this file also loads without a browser
const initLights = new Float32Array(4);
const init = new Uint32Array([4, 0, 0, 0]);
const pageStages = ['sections', 'joinRuns', 'measure', 'curves', 'admit', 'axes', 'rows', 'lettering', 'pointMarks'];
const programs = new WeakMap();
/** The long programs behind every page, compiled once for a device and off its
 * graphics thread. A blocking compile stops the browser's graphics process,
 * which is ended when it does not answer for too long. Hosts await `ready`
 * under their loading screen, so that play does not start unseen. */
export function pagePrograms(device) {
    const known = programs.get(device);
    if (known)
        return known;
    const module = device.createShaderModule({ label: 'MAIN section construction', code: buildInk });
    const stages = {};
    let left = pageStages.length;
    const made = {};
    made.ready = new Promise((resolve, reject) => {
        for (const entryPoint of pageStages)
            device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } }).then(stage => {
                stages[entryPoint] = stage;
                if (!--left) {
                    made.stages = stages;
                    resolve();
                }
            }, reject);
    });
    programs.set(device, made);
    return made;
}
export class PhysicalFrame {
    programs;
    controller;
    lighting;
    geometry;
    materials;
    paint;
    layers = [];
    camera;
    font;
    rowEnds = new Uint32Array(0);
    spaces = [''];
    stream = false;
    // Keep completed snapshots for one 60 Hz interval. Burst size varies
    // with the browser and GPU, so a fixed page count loses real frames.
    pages = [];
    queuedBytes = 0;
    discardPages() {
        this.pages.length = 0;
        this.queuedBytes = 0;
    }
    takePage() {
        const page = this.pages.shift();
        if (page)
            this.queuedBytes -= page.snapshot.byteLength;
        return page;
    }
    expirePages(now, incoming = 0) {
        while (this.pages.length && (now - this.pages[0].readyAt > 1000 / 60 ||
            this.queuedBytes + incoming > 256 * 1024))
            this.takePage();
    }
    displayed;
    displayEpoch = 0;
    settled;
    field;
    regions;
    intervalKeys;
    intervals;
    mesh;
    drawing;
    ink;
    textures = [];
    views = [];
    tickets = [];
    shown;
    spans;
    history;
    previousClip;
    labels;
    width = 0;
    height = 0;
    limit = 0;
    serial = 0;
    generation = 0;
    pending = new Map();
    sink = null;
    waiting = [];
    buffer(size, usage = storage) { return this.device.createBuffer({ label: 'MAIN GPU page', size, usage }); }
    /** Settles when pages can be drawn; rejects when a program cannot compile. */
    get ready() { return this.programs.ready; }
    static async create(device, format, progress) {
        progress?.(0, 'geometry');
        return new PhysicalFrame(device, format);
    }
    /** Material programs that are still compiling. */
    get compiling() { return this.materials.compiling; }
    device;
    constructor(device, format, control = pageState()) {
        this.device = device;
        this.controller = control;
        const failed = (error) => control.fail(error);
        this.camera = this.buffer(272, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        this.lighting = this.buffer(16 * (1 + 3 * 32));
        this.geometry = new Geometry(device, this.camera);
        this.materials = new NativeMaterialPasses(device, this.camera, failed);
        const data = masks();
        this.font = this.buffer(data.byteLength);
        device.queue.writeBuffer(this.font, 0, data);
        this.programs = pagePrograms(device);
        this.programs.ready.catch(failed);
        const module = device.createShaderModule({ label: 'MAIN native text', code: display });
        const render = (entryPoint, fragment) => device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint }, primitive: { topology: 'triangle-strip' }, fragment: { module, entryPoint: fragment, targets: [{ format }] } });
        this.ink = render('letter', 'ink');
        this.mesh = render('sheet', 'mesh');
        this.drawing = render('sheet', 'drawing');
        this.controller.exportText = async (frame) => {
            const page = frame === undefined ? this.shown :
                this.displayed?.frame === frame ? this.displayed : this.shown?.frame === frame ? this.shown : undefined;
            if (!page)
                return [];
            const generation = this.generation, exported = await this.export(page);
            return generation === this.generation ? [exported] : [];
        };
        this.controller.displayText = async () => {
            this.stream = true;
            if (this.controller.paused)
                this.discardPages();
            else
                this.expirePages(performance.now());
            const ticket = this.takePage() ?? this.shown;
            if (!ticket)
                return [];
            const page = { ...ticket }, request = ++this.displayEpoch;
            // Startup and resumed selection can inherit a count-only ticket.
            // Freeze its marks with its serial before a later frame recycles it.
            if (!page.snapshot) {
                page.snapshot = await this.readMarks(page);
                if (request !== this.displayEpoch)
                    return [];
                page.count = page.snapshot.length / 4;
                if (this.shown?.serial === page.serial) {
                    this.shown.snapshot = page.snapshot;
                    this.shown.count = page.count;
                }
            }
            this.displayed = page;
            if (page.lettering) {
                if (page.lettering === 'full')
                    return [await this.export(page)];
                const rows = this.orderedRows(page.snapshot, this.height);
                return [this.plainLetters(page.frame, page.snapshot, rows) ?? await this.export(page, rows)];
            }
            return [this.displayRows(page) ?? await this.export(page)];
        };
        this.controller.suspendText = () => { this.controller.textVisible = false; this.stream = false; this.displayEpoch++; this.displayed = undefined; this.discardPages(); };
    }
    /** Drops the page and everything of its size. The next `encode` starts anew. */
    release() {
        this.generation++;
        this.displayEpoch++;
        this.displayed = undefined;
        this.shown = undefined;
        this.discardPages();
        for (const t of this.tickets) {
            t.command.destroy();
            t.marks.destroy();
            if (!t.busy)
                t.read.destroy();
        }
        for (const part of [...this.textures, this.settled, this.spans, this.history, this.field, this.regions, this.intervals, this.intervalKeys, this.labels])
            part?.destroy();
        this.tickets = [];
        this.textures = [];
        this.width = 0;
        this.previousClip = undefined;
        this.settled = this.spans = this.history = this.field = this.regions = this.intervals = this.intervalKeys = this.labels = undefined;
    }
    resize(w, h, labels) {
        this.release();
        this.width = w;
        this.height = h;
        this.limit = Math.max(2048, labels);
        this.textures = [...pictureFormats, 'depth32float'].map(format => this.device.createTexture({ size: [w, h], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }));
        this.views = this.textures.map(t => t.createView());
        this.spans = this.buffer(Math.ceil(w / 16) * Math.ceil(h / 17) * 32);
        this.labels = this.buffer(this.limit * 16);
        // Double-buffer tone/LOD and edge correspondence independently.
        // Keep the last emitted native positions for the row solver.
        // Two phases of receivers, words, masks, positions, links, curves and four stroke records.
        // Twenty geometry/text planes plus two native-position provenance planes.
        this.history = this.buffer(this.spans.size / 2 * 22);
        this.field = this.buffer(this.spans.size / 4 * 6);
        this.regions = this.buffer(this.spans.size * 6);
        this.intervals = this.buffer(this.spans.size * 12);
        this.intervalKeys = this.buffer(this.spans.size * 6);
    }
    ticket() {
        const t = this.tickets.find(t => !t.busy && t !== this.shown);
        if (t)
            return t;
        const ticket = { groups: new Map(), marks: this.buffer(this.spans.size * 3 + this.labels.size, storage | GPUBufferUsage.COPY_SRC), command: this.buffer(16 + this.spans.size / 8 + 4 * Math.ceil(this.width / 32) * this.height, storage | GPUBufferUsage.COPY_SRC | GPUBufferUsage.INDIRECT),
            read: this.buffer(16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST), frame: 0, count: 0, busy: false, serial: 0 };
        this.tickets.push(ticket);
        return ticket;
    }
    readyPresentation(_input) { return true; }
    requestPresentation() { }
    nextTextFrame() { return new Promise(resolve => this.waiting.push(resolve)); }
    setTextSink(sink) { this.sink = sink; }
    discardFrame(encoder) {
        for (const [key, t] of this.pending)
            if (!encoder || key === encoder) {
                t.busy = false;
                this.pending.delete(key);
            }
    }
    encode(input) {
        const { width: w, height: h, encoder: e, target } = input, c = this.controller;
        if (!target || !w || !h)
            return () => { };
        const stages = this.programs.stages;
        if (!stages) {
            // Blank paper. The page stays pending, so its loading screen stays up.
            e.beginRenderPass({ label: 'MAIN paper before the first page', colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: [1, 1, 1, 1] }] }).end();
            return () => { };
        }
        const labels = [];
        let groupId = 0, opaque = true;
        for (const label of input.labels ?? []) {
            let x = Math.round(label.anchor[0]);
            const row = Math.floor(label.anchor[1] / 17);
            if (row < 0 || row >= Math.ceil(h / 17) || label.opacity <= 0)
                continue;
            if (label.opacity !== 1)
                opaque = false;
            const visible = label.depth !== undefined;
            const group = visible ? ++groupId : 0;
            if (group > 253)
                continue;
            const glyphIds = Array.from(label.text, ch => indices.get(ch)).filter((id) => id !== undefined);
            const width = glyphIds.reduce((n, id) => n + glyphs[id].advance, 0);
            const center = x;
            if (visible)
                x -= Math.floor(width / 2);
            if (visible && (x < 0 || x + width > w))
                continue;
            const depth = visible ? new Uint32Array(new Float32Array([label.depth]).buffer)[0] : 0;
            for (const g of glyphIds) {
                if (x >= 0 && x < w && (visible || glyphs[g].text.trim()))
                    labels.push(x, row, g, (label.color & 0xffffff) | (group << 24), center, Math.floor(label.anchor[1]), depth, 0);
                x += glyphs[g].advance;
            }
        }
        if (w !== this.width || h !== this.height || labels.length / 4 > this.limit)
            this.resize(w, h, labels.length / 4);
        const q = this.device.queue, cols = Math.ceil(w / 16), rows = Math.ceil(h / 17);
        const uniforms = new Float32Array(68);
        uniforms.set(input.clipFromWorld);
        const inv = input.worldFromClip;
        if (input.pose) {
            uniforms.set(input.pose.eye, 24);
            uniforms[27] = 0.4;
        }
        else if (inv && inv[11])
            uniforms.set([inv[8] / inv[11], inv[9] / inv[11], inv[10] / inv[11], 0.4], 24);
        const l = input.light ?? [0.35, 0.8, 0.42], len = Math.hypot(...l) || 1;
        for (let i = 0; i < 3; i++)
            uniforms[16 + i] = l[i] / len;
        uniforms[19] = depthPerPixel(input.clipFromWorld, h);
        new Uint32Array(uniforms.buffer).set([w, h, cols, rows], 20);
        const update = !c.paused || !this.shown;
        if (update) {
            if (inv) {
                uniforms.set(inv, 28);
                if (this.previousClip) {
                    if (relatedViews(this.previousClip, input.clipFromWorld))
                        uniforms.set(this.previousClip, 44);
                    else
                        this.previousClip = undefined;
                }
                uniforms[60] = this.previousClip ? 1 : 0;
                uniforms[61] = this.serial % 2;
                uniforms[62] = input.casts === false ? 0 : 1;
                if (input.fog)
                    uniforms.set(input.fog, 64);
                uniforms[63] = 1 + (input.layers?.length ?? 0);
                (this.previousClip ??= new Float32Array(16)).set(input.clipFromWorld);
            }
            else
                this.previousClip = undefined;
            // Fourth environment lane asks the layout pass to tag replaceable tone.
            uniforms[67] = input.points || groupId ? 1 : 0;
            q.writeBuffer(this.camera, 0, uniforms);
            q.writeBuffer(this.lighting, 0, input.lighting ?? initLights);
            const count = 1 + (input.layers?.length ?? 0);
            const colors = this.views.slice(0, 3);
            const forms = this.materials.settle(input.native, input.geometry);
            this.materials.veil(e, forms, this.field, w, h);
            this.geometry.encode(e, forms.geometry, colors, this.views[3], this.field, count > 1 ? { index: 0, count, width: w, height: h } : undefined, forms.shapes.length ? pass => this.materials.shape(pass, forms) : undefined);
            for (const [i, layer] of (input.layers ?? []).entries()) {
                let slot = this.layers[i];
                if (!slot) {
                    const camera = this.buffer(272, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
                    this.layers[i] = slot = { camera, geometry: new Geometry(this.device, camera) };
                }
                uniforms.set(layer.clipFromWorld);
                if (layer.pose)
                    uniforms.set(layer.pose.eye, 24);
                if (layer.worldFromClip)
                    uniforms.set(layer.worldFromClip, 28);
                q.writeBuffer(slot.camera, 0, uniforms);
                // Only the base camera's materials are sampled. A foreground camera
                // keeps its glass and deformed forms as ordinary surfaces.
                const { geometry, glass, shapes } = this.materials.settle(layer.native, layer.geometry);
                slot.geometry.encode(e, [...geometry, ...glass, ...shapes.flatMap(shape => shape.rest)], colors, this.views[3], this.field, { index: i + 1, count, width: w, height: h });
            }
            const paint = this.materials.finish(e, this.views, forms, this.field, w, h);
            if (paint !== this.paint) {
                this.paint = paint;
                for (const t of this.tickets)
                    t.groups.delete(stages.sections);
            }
        }
        const t = update ? this.ticket() : this.shown;
        // Every binding except the active label range lives at least as long
        // as its ticket. Resizing retires the tickets and their groups together.
        const group = (pipeline, slots) => {
            const cached = t.groups.get(pipeline);
            if (cached)
                return cached;
            const resources = [this.camera, this.views[0], this.views[1], this.font, t.marks, t.command, this.spans, this.labels, this.intervals, this.intervalKeys, this.views[3], this.history, this.regions, this.field, input.points, this.lighting, this.views[2], this.paint];
            const bindingGroup = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: slots.map(binding => {
                    const b = resources[binding];
                    return { binding, resource: binding === 1 || binding === 2 || binding === 10 || binding === 16 || binding === 17 ? b : { buffer: b, ...(binding === 7 ? { size: labels.length * 4 } : {}) } };
                }) });
            if (pipeline !== stages.lettering && pipeline !== stages.pointMarks)
                t.groups.set(pipeline, bindingGroup);
            return bindingGroup;
        };
        if (update) {
            t.busy = true;
            t.frame = input.engineFrame;
            t.serial = ++this.serial;
            this.pending.set(e, t);
            e.clearBuffer(t.command, 16);
            q.writeBuffer(t.command, 0, init);
            if (labels.length)
                q.writeBuffer(this.labels, 0, Uint32Array.from(labels));
            let pass = e.beginComputePass({ label: 'MAIN visible contour demands' });
            const run = (p, slots, x, y = 1) => { pass.setPipeline(p); pass.setBindGroup(0, group(p, slots)); pass.dispatchWorkgroups(x, y); };
            run(stages.sections, [0, 1, 2, 5, 6, 10, 11, 12, 13, 15, 16, 17], cols, rows);
            run(stages.joinRuns, [0, 1, 3, 6, 11, 12, 13], cols, rows);
            run(stages.measure, [0, 1, 2, 5, 9, 12, 16], Math.ceil(cols / 8), rows * 3);
            run(stages.curves, [0, 1, 2, 3, 5, 8, 9, 10, 11, 12, 16], Math.ceil(cols / 8), rows * 3);
            // The second span plane held raw masks consumed by joinRuns. Reuse it
            // only after that dispatch and the curve work have completed.
            pass.end();
            e.clearBuffer(this.spans, cols * rows * 16, cols * rows * 16);
            pass = e.beginComputePass({ label: 'MAIN shared axes and native rows' });
            run(stages.admit, [0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 16], rows);
            run(stages.axes, [0, 6, 11], Math.ceil(cols * rows * 2 / 64));
            run(stages.rows, [0, 1, 2, 3, 4, 5, 6, 11, 12, 16], rows);
            t.details = !!(input.points || groupId);
            t.lettering = !t.details && labels.length ? (opaque ? 'opaque' : 'full') : undefined;
            if (labels.length)
                run(stages.lettering, [0, 4, 5, 7, 10], Math.ceil(labels.length / 8 / 64));
            if (input.points)
                run(stages.pointMarks, [0, 4, 5, 10, 14], Math.ceil(input.points.size / 16 / 64));
            pass.end();
            // Size the next read from raw GPU marks, before removing colliding points.
            const estimate = (this.shown?.rawCount ?? 0) + 128;
            const bytes = t.details && c.ascii && !c.underlay ? Math.min(t.marks.size, 4096 * Math.ceil(Math.max(estimate, 1024) / 256)) :
                this.stream && c.ascii && !c.underlay && !c.overlay ? Math.min(t.marks.size, 65536, 4096 * Math.ceil(estimate / 256)) : 0;
            if (t.read.size < 16 + bytes) {
                t.read.destroy();
                t.read = this.buffer(16 + bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
            }
            e.copyBufferToBuffer(t.command, 0, t.read, 0, 16);
            if (bytes)
                e.copyBufferToBuffer(t.marks, 0, t.read, 16, bytes);
            t.snapshot = undefined;
            t.copied = bytes;
        }
        const render = e.beginRenderPass({ label: 'MAIN presented native page', colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: [1, 1, 1, 1] }] });
        if (!c.ascii || c.overlay || c.underlay) {
            const p = c.ascii && c.underlay ? this.drawing : this.mesh;
            render.setPipeline(p);
            render.setBindGroup(0, group(p, p === this.mesh ? [0, 1] : [0, 1, 10]));
            render.draw(3);
        }
        // The DOM consumes exactly the same marks. Keep canvas drawing for
        // startup, mixed modes and fallback, but do not rasterize hidden glyphs.
        if (c.ascii && !c.underlay && (!this.stream || !c.textVisible || c.overlay)) {
            render.setPipeline(this.ink);
            // In capture mode, draw the exact settled tape currently serving the DOM.
            // Never overwrite a ticket still owned by an encoder or pending readback.
            const settled = t.details && !c.overlay ? (this.displayed ?? this.shown)?.snapshot : undefined;
            if (settled) {
                this.settled ??= this.buffer(t.marks.size);
                if (settled.length)
                    q.writeBuffer(this.settled, 0, settled);
                render.setBindGroup(0, this.device.createBindGroup({ layout: this.ink.getBindGroupLayout(0), entries: [
                        { binding: 0, resource: { buffer: this.camera } }, { binding: 3, resource: { buffer: this.font } }, { binding: 4, resource: { buffer: this.settled } }
                    ] }));
                render.draw(4, settled.length / 4);
            }
            else {
                render.setBindGroup(0, group(this.ink, [0, 3, 4]));
                render.drawIndirect(t.command, 0);
            }
        }
        render.end();
        const epoch = this.generation;
        return (submitted) => {
            if (!update || !this.pending.delete(e))
                return;
            // Mapping already waits for this ticket's GPU copy. Hosts that supply
            // their own submission witness still gate publication on both results.
            const mappedPage = t.read.mapAsync(GPUMapMode.READ);
            const ready = submitted ? Promise.all([submitted, mappedPage]) : mappedPage;
            void ready.then(async () => {
                const mapped = new Uint32Array(t.read.getMappedRange());
                t.rawCount = t.count = mapped[1];
                if (t.count * 16 <= (t.copied ?? 0))
                    t.snapshot = mapped.slice(4, 4 + t.count * 4);
                t.read.unmap();
                if (epoch !== this.generation || t.serial <= (this.shown?.serial ?? 0))
                    return;
                // A turn can reveal more marks than the previous page predicted. Keep
                // this ticket busy until its complete immutable page has been copied.
                // Publishing the partial ticket would force every reader to export it
                // again, and a later frame could recycle its marks during that export.
                if (t.snapshot && t.details)
                    t.snapshot = placeDetails(t.snapshot, w, g => glyphs[g].advance);
                else if (!t.snapshot && (this.stream || t.details) && c.ascii && !c.underlay && !c.overlay) {
                    t.snapshot = await this.readMarks(t);
                }
                if (t.details && t.snapshot)
                    t.count = t.snapshot.length / 4;
                if (epoch !== this.generation || t.serial <= (this.shown?.serial ?? 0))
                    return;
                // Never carry pages across camera cuts or a missing mark snapshot.
                if (!this.stream || !t.snapshot || c.paused || !uniforms[60])
                    this.discardPages();
                if (this.stream && t.snapshot && !c.paused) {
                    const readyAt = performance.now();
                    this.expirePages(readyAt, t.snapshot.byteLength);
                    this.pages.push({ ...t, readyAt });
                    this.queuedBytes += t.snapshot.byteLength;
                }
                this.shown = t;
                c.residentFrames.set(0, { frame: t.frame, glyphCount: t.count });
                c.pending = false;
                c.pendingStage = undefined;
                c.onState();
                if (this.sink || this.waiting.length) {
                    const waiting = this.waiting.splice(0);
                    void this.export(t).then(frame => { this.sink?.(frame); waiting.forEach(f => f(frame)); });
                }
            }).catch(async (error) => {
                // A rejected host fence does not settle an outstanding map. Keep its
                // ticket busy until the map fails or the mapped range can be released.
                if (t.read.mapState === 'pending')
                    await mappedPage.catch(() => { });
                if (t.read.mapState === 'mapped')
                    t.read.unmap();
                if (epoch === this.generation)
                    c.fail(String(error));
            }).finally(() => { t.busy = false; if (epoch !== this.generation)
                t.read.destroy(); });
        };
    }
    gapText(gap) {
        let text = this.spaces[gap];
        if (text === undefined) {
            const plan = nativeSpacePlan(gap, 0, false, false, 'preformatted');
            if (!plan)
                return;
            text = this.spaces[gap] = '　'.repeat(plan.full) + ' '.repeat(plan.half);
        }
        return text;
    }
    // Lettering is appended by independent GPU lanes after the geometry.
    // Sort offsets, keeping equal pens stable and the export snapshot intact.
    orderedRows(words, height) {
        const rows = Array.from({ length: Math.ceil(height / 17) }, () => []);
        for (let i = 0; i < words.length; i += 4)
            rows[words[i + 1]].push(i);
        for (const row of rows)
            if (row.length > 1)
                row.sort((a, b) => words[a] - words[b]);
        return rows;
    }
    plainLetters(frame, words, rows) {
        const nativeRows = [];
        for (const row of rows) {
            let pen = 0, text = '';
            for (const i of row) {
                const color = words[i + 3];
                if ((color >>> 24) !== 0 || !isDefaultTextInk(color | 0xff000000))
                    return;
                const x = words[i], g = glyphs[words[i + 2]];
                const gap = this.gapText(x - pen);
                if (gap === undefined)
                    return;
                text += gap + g.text;
                pen = x + g.advance;
            }
            nativeRows.push(text);
        }
        return { frame, nativeRows, page: { extent_px: [this.width, this.height] } };
    }
    // Geometry marks are emitted in x order by one invocation per row.
    // Keep sparse coloured annotations as offsets into the joined native text.
    // Settled detail rows are already ordered. Raw marks still take the full
    // export path if out of order or carrying unclassified colour metadata.
    displayRows(t) {
        const words = t.snapshot;
        if (!words)
            return;
        const n = Math.ceil(this.height / 17), rows = Array(n).fill('');
        let runs;
        if (this.rowEnds.length !== n)
            this.rowEnds = new Uint32Array(n);
        else
            this.rowEnds.fill(0);
        for (let i = 0; i < words.length; i += 4) {
            const x = words[i], r = words[i + 1], g = glyphs[words[i + 2]];
            const color = words[i + 3];
            if (r >= n || x < this.rowEnds[r] || (!t.details && color !== 0x111111))
                return;
            const spaces = this.gapText(x - this.rowEnds[r]);
            if (spaces === undefined)
                return;
            if (color !== 0x111111) {
                // Row buckets may arrive in any order. Store row and end offset for
                // now, then resolve absolute UTF-16 offsets in a single prefix pass.
                const start = rows[r].length + spaces.length;
                (runs ??= []).push([r, start, color]);
            }
            rows[r] += spaces + g.text;
            this.rowEnds[r] = x + g.advance;
        }
        if (runs) {
            let offset = 0;
            for (let i = 0; i < n; i++) {
                this.rowEnds[i] = offset;
                offset += rows[i].length + 1;
            }
            runs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
            let length = 0;
            for (const run of runs) {
                const [r, k, color] = run, start = this.rowEnds[r] + k;
                const end = start + (rows[r].codePointAt(k) > 65535 ? 2 : 1), last = runs[length - 1];
                if (last && last[1] === start && last[2] === color) {
                    last[1] = end;
                    continue;
                }
                run[0] = start;
                run[1] = end;
                runs[length++] = run;
            }
            runs.length = length;
        }
        return { frame: t.frame, nativeRows: rows, ...(runs ? { inkRuns: runs } : {}), page: { extent_px: [this.width, this.height] } };
    }
    async readMarks(t) {
        const count = t.rawCount ?? t.count, details = t.details, width = this.width;
        if (count * 16 > t.marks.size)
            throw Error('MAIN mark count exceeds its page buffer');
        const read = this.buffer(Math.max(16, count * 16), GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        const enc = this.device.createCommandEncoder();
        enc.copyBufferToBuffer(t.marks, 0, read, 0, read.size);
        this.device.queue.submit([enc.finish()]);
        try {
            await read.mapAsync(GPUMapMode.READ);
            const words = new Uint32Array(read.getMappedRange().slice(0, count * 16));
            return details ? placeDetails(words, width, g => glyphs[g].advance) : words;
        }
        finally {
            read.destroy();
        }
    }
    async export(t, ordered) {
        const { frame } = t, w = this.width, h = this.height;
        const words = t.snapshot ?? await this.readMarks(t);
        const chars = [], rows = ordered ?? this.orderedRows(words, h);
        const ends = [];
        const nativeRows = rows.map((items, r) => {
            let x = 0, text = '';
            const add = (code, width, color) => { text += String.fromCodePoint(code); chars.push([code, x, r * 17, width, 0, color, 0xffffffff]); x += width; };
            for (const i of items) {
                const start = words[i], g = glyphs[words[i + 2]];
                const spaces = this.gapText(start - x) ?? '';
                for (let k = 0; k < spaces.length; k++) {
                    const code = spaces.charCodeAt(k);
                    add(code, code === 32 ? 5 : 11, 0xff111111);
                }
                x = start;
                add(g.text.codePointAt(0), g.advance, words[i + 3] | 0xff000000);
            }
            ends.push([x, []]);
            return text;
        });
        return { schema: 'true_ff.text_frame.v1', inkOrder: 'rgb', frame, engine_frame: frame, row_pitch_px: 17, page_shift_px: [0, 0], font_sha256: fontHash, whitespace: 'preformatted', chars, nativeRows,
            page: { extent_px: [w, h], full_advance_px: 11, glyph_only: true, rows: ends }, raster: { origin_px: [0, 0], scale: 1, size_px: [w, h] } };
    }
    dispose() { this.discardFrame(); this.release(); this.materials.dispose(); this.geometry.dispose(); for (const l of this.layers) {
        l.geometry.dispose();
        l.camera.destroy();
    } this.camera.destroy(); this.lighting.destroy(); this.font.destroy(); }
}
