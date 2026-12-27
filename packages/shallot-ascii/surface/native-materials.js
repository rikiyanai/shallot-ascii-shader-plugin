import { sampleSize } from './surface-paint.js';
import { isClosedRound } from './radial-source.js';
import { glassEdges, glassPasses, page, through } from './glass-lines.js';
import { Geometry, pictureFormats } from './geometry.js';
/** A receiver kind whose surfaces let light through. */
export const glassKind = 1;
// The farthest of the four pixels around a sample. The tolerance covers the
// engine's quantized vertex stream; the owner test above covers the rest.
const visibility = page + `
struct View {head:array<vec4f,15>,history:vec4f,fog:vec4f}
@group(0) @binding(0) var<uniform> view:View;
@group(0) @binding(1) var depth:texture_depth_2d;
// The paint target is masked, yet Safari reads a lone depth as its color.
struct Visible {@location(0) masked:vec4f,@builtin(frag_depth) depth:f32}
@fragment fn resolve(@builtin(position) p:vec4f)->Visible{
 let first=vec2i(floor(p.xy*vec2f(${sampleSize})-0.5));
 let last=vec2i(textureDimensions(depth))-1;
 var far=1.0;
 for(var k=0;k<4;k++){far=min(far,textureLoad(depth,clamp(first+vec2i(k&1,k>>1u),vec2i(0),last),0));}
 return Visible(vec4f(),clamp(far*max(view.history.w,1.0)*0.998,0.0,1.0));
}`;
const shaped = (program) => program.code + `
@group(3) @binding(0) var<uniform> shapeMesh:vec4u;
struct ShapeVertex {@builtin(position) pos:vec4f,@location(0) world:vec3f,@location(1) @interpolate(flat) entity:u32}
struct ShapePixel {@location(0) surface:vec4f,@location(1) owner:vec2u,@location(2) traits:u32}
@vertex fn shapeVertex(@builtin(vertex_index) v:u32,@builtin(instance_index) i:u32)->ShapeVertex{
 let p=${program.entry}(v,i);return ShapeVertex(p.${program.position},p.world,p.eid);
}
@fragment fn shapeSurface(v:ShapeVertex)->ShapePixel{
 return ShapePixel(vec4f(normalize(cross(dpdy(v.world),dpdx(v.world))),v.pos.w),vec2u(shapeMesh.x,v.entity),0u);
}`;
const attachment = 0x14; // RENDER_ATTACHMENT|TEXTURE_BINDING, as a number: this file also loads without a browser
/** A pipeline the device compiles off the frame. Absent until it is ready. */
class Later {
    made;
    settled = false;
    constructor(compile, failed) {
        compile().then(made => { this.made = made; }, failed).finally(() => { this.settled = true; });
    }
    get waiting() { return !this.settled; }
    get ready() { return !!this.made; }
    /** Only for a pass that was asked for with `ready` before. */
    get() { if (!this.made)
        throw Error('MAIN used a program before it was compiled'); return this.made; }
}
/** GPU resources exist only once a view shows such a material. */
export class NativeMaterialPasses {
    paint;
    empty;
    none;
    samples;
    glass;
    shapes = new WeakMap();
    made = new Set();
    resolve;
    edges;
    seen;
    shown;
    owners;
    ownerLayout;
    glassLayout;
    device;
    camera;
    failed;
    /** `failed` hears of a program that cannot compile. Its material stays plain. */
    constructor(device, camera, failed) {
        this.device = device;
        this.camera = camera;
        this.failed = failed;
        this.empty = device.createTexture({ label: 'MAIN no native paint', size: [1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
        this.paint = this.none = this.empty.createView();
    }
    /** How many passes asked for earlier are still compiling. */
    get compiling() { for (const later of this.made)
        if (!later.waiting)
            this.made.delete(later); return this.made.size; }
    later(describe) { return this.track(() => this.device.createRenderPipelineAsync(describe())); }
    track(compile) { const later = new Later(compile, this.failed); this.made.add(later); return later; }
    /** Give every entity whose programs are compiled to them. The first question
     * starts the missing work; until it is done an entity keeps its plain form. */
    settle(native, geometry) {
        const plain = { geometry, glass: [], shapes: [] };
        if (!native)
            return plain;
        const show = this.shown ??= this.track(() => native.compileDisplay()), known = new Map();
        const glass = [], shapes = [], replaced = new Set();
        const receivers = native.receivers.filter(draw => {
            const receiver = draw.group, answered = known.get(receiver);
            if (answered !== undefined)
                return answered;
            const isGlass = !!(receiver.kind & glassKind), shape = !!receiver.shape && !receiver.transparent;
            const ready = this.ready(receiver, isGlass, shape, native.format, native.depthFormat) && show.ready;
            known.set(receiver, ready);
            if (!ready)
                return false;
            const rest = receiver.members.map(({ eid }) => {
                const { form, unlit } = native.plain.get(eid);
                form.diffuse = undefined;
                form.unlit = unlit;
                if (shape || isGlass)
                    replaced.add(form);
                return form;
            });
            if (shape)
                shapes.push({ draw, rest });
            else if (isGlass)
                glass.push(...rest);
            return true;
        });
        if (!receivers.length)
            return plain;
        return { geometry: replaced.size ? geometry.filter(form => !replaced.has(form)) : geometry, glass, shapes, native: { source: native, receivers, show: show.get() } };
    }
    ready(receiver, glass, shape, format, depthFormat) {
        const device = this.device;
        this.resolve ??= this.later(() => {
            const module = device.createShaderModule({ label: 'MAIN native paint visibility', code: visibility });
            return { label: 'MAIN native paint visibility', layout: 'auto', vertex: { module, entryPoint: 'page' },
                fragment: { module, entryPoint: 'resolve', targets: [{ format, writeMask: 0 }] },
                depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: 'always' } };
        });
        let ready = this.resolve.ready;
        if (glass) {
            if (!this.edges) {
                const module = device.createShaderModule({ label: 'MAIN glass edges', code: glassEdges });
                const entries = [0, 1, 2, 3].map(binding => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: ['unfilterable-float', 'uint', 'uint', 'depth'][binding] } }));
                const layout = device.createPipelineLayout({ bindGroupLayouts: [this.glassLayout = device.createBindGroupLayout({ entries })] });
                this.edges = glassPasses.map(({ entry, depth }) => this.later(() => ({ label: 'MAIN glass ' + entry, layout, vertex: { module, entryPoint: 'page' },
                    fragment: { module, entryPoint: entry, targets: pictureFormats.map(format => ({ format })) },
                    depthStencil: { format: 'depth32float', depthWriteEnabled: depth, depthCompare: 'greater-equal' } })));
            }
            this.seen ??= this.track(() => device.createComputePipelineAsync({ label: 'MAIN lines through glass', layout: 'auto',
                compute: { module: device.createShaderModule({ label: 'MAIN lines through glass', code: through }), entryPoint: 'through' } }));
            ready = this.edges.map(edge => edge.ready).every(Boolean) && this.seen.ready && ready;
        }
        if (shape) {
            const { owner, layouts, program } = receiver.shape;
            let own = this.shapes.get(owner);
            if (!own) {
                const last = this.ownerLayout ??= device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { hasDynamicOffset: true, minBindingSize: 16 } }] });
                this.shapes.set(owner, own = this.later(() => {
                    const module = device.createShaderModule({ label: 'MAIN material shape', code: shaped(program) });
                    return { label: 'MAIN material shape', layout: device.createPipelineLayout({ bindGroupLayouts: [...layouts, last] }),
                        vertex: { module, entryPoint: 'shapeVertex' }, fragment: { module, entryPoint: 'shapeSurface', targets: pictureFormats.map(format => ({ format })) },
                        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' } };
                }));
            }
            ready = own.ready && ready;
        }
        return ready;
    }
    /** Draw glass by itself, before the picture's own geometry. */
    veil(e, { glass }, field, width, height) {
        if (!glass.length)
            return;
        const veil = this.glass ??= { geometry: new Geometry(this.device, this.camera), textures: [], views: [] };
        if (veil.textures[0]?.width !== width || veil.textures[0].height !== height) {
            veil.textures.forEach(texture => texture.destroy());
            veil.textures = [...pictureFormats, 'depth32float'].map(format => this.device.createTexture({ label: 'MAIN glass', size: [width, height], format, usage: attachment }));
            veil.views = veil.textures.map(texture => texture.createView());
            veil.bind = this.device.createBindGroup({ layout: this.glassLayout, entries: veil.views.map((resource, binding) => ({ binding, resource })) });
        }
        veil.geometry.encode(e, glass, veil.views.slice(0, 3), veil.views[3], field);
    }
    /** Draw deformed surfaces inside the picture's geometry pass. */
    shape(pass, { shapes }) {
        if (!shapes.length)
            return;
        if (!this.owners || this.owners.capacity < shapes.length) {
            this.owners?.buffer.destroy();
            const capacity = Math.ceil(shapes.length * 1.5);
            const buffer = this.device.createBuffer({ label: 'MAIN shaped meshes', size: capacity * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            this.owners = { buffer, capacity, bind: this.device.createBindGroup({ layout: this.ownerLayout, entries: [{ binding: 0, resource: { buffer, size: 16 } }] }) };
        }
        const { buffer, bind } = this.owners, ids = new Uint32Array(shapes.length * 64);
        shapes.forEach(({ rest }, i) => { ids[i * 64] = rest[0].sourceDomain; });
        this.device.queue.writeBuffer(buffer, 0, ids);
        shapes.forEach(({ draw: { group: receiver, first, count } }, i) => {
            pass.setPipeline(this.shapes.get(receiver.shape.owner).get());
            receiver.groups.forEach((group, index) => pass.setBindGroup(index, group));
            pass.setBindGroup(3, bind, [i * 256]);
            pass.setIndexBuffer(receiver.index, 'uint32');
            pass.drawIndexed(receiver.indexCount, count, receiver.indexBase, 0, first);
        });
    }
    /** After the geometry pass: native paint, then glass. The paint goes first,
     * while the depth still belongs to what stands behind a glass. Returns the
     * paint; one empty texel says there is none. */
    finish(e, views, { native, glass }, field, width, height) {
        if (!glass.length)
            return this.native(e, views, native, width, height);
        const veil = this.glass, round = glass.some(form => isClosedRound(form.positions, form.indices, form.revision));
        if (round) {
            const pipeline = this.seen.get();
            const pass = e.beginComputePass({ label: 'MAIN lines through glass' });
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.camera } },
                    { binding: 1, resource: views[0] }, { binding: 4, resource: veil.views[0] }, { binding: 5, resource: veil.views[2] }, { binding: 6, resource: veil.views[3] }, { binding: 7, resource: { buffer: field } }, { binding: 10, resource: views[3] }] }));
            pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
            pass.end();
        }
        const paint = this.native(e, views, native, width, height);
        const pass = e.beginRenderPass({ label: 'MAIN glass edges', colorAttachments: views.slice(0, 3).map(view => ({ view, loadOp: 'load', storeOp: 'store' })),
            depthStencilAttachment: { view: views[3], depthLoadOp: 'load', depthStoreOp: 'store' } });
        pass.setBindGroup(0, veil.bind);
        glassPasses.forEach(({ depth }, i) => { if (round || !depth) {
            pass.setPipeline(this.edges[i].get());
            pass.draw(3);
        } });
        pass.end();
        return paint;
    }
    native(e, views, native, width, height) {
        if (!native) {
            this.releaseSamples();
            return this.paint;
        }
        const { format, depthFormat } = native.source;
        const w = Math.ceil(width / 16) * 2, h = Math.ceil(height / 17) * 2;
        if (this.samples?.color.width !== w || this.samples.color.height !== h) {
            this.releaseSamples();
            const color = this.device.createTexture({ label: 'MAIN native paint', size: [w, h], format, usage: attachment | GPUTextureUsage.COPY_SRC });
            const shown = this.device.createTexture({ label: 'MAIN displayed paint', size: [w, h], format, usage: attachment | GPUTextureUsage.COPY_DST });
            const depth = this.device.createTexture({ label: 'MAIN native paint depth', size: [w, h], format: depthFormat, usage: GPUTextureUsage.RENDER_ATTACHMENT });
            this.samples = { color, depth, shown, views: [color.createView(), depth.createView(), shown.createView()] };
            this.paint = this.samples.views[2];
        }
        const samples = this.samples;
        if (samples.group?.depth !== views[3])
            samples.group = { depth: views[3], bind: this.device.createBindGroup({ layout: this.resolve.get().getBindGroupLayout(0),
                    entries: [{ binding: 0, resource: { buffer: this.camera } }, { binding: 1, resource: views[3] }] }) };
        const pass = e.beginRenderPass({ label: 'MAIN native paint', colorAttachments: [{ view: samples.views[0], loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
            depthStencilAttachment: { view: samples.views[1], depthLoadOp: 'clear', depthClearValue: 0, depthStoreOp: 'discard' } });
        pass.setPipeline(this.resolve.get());
        pass.setBindGroup(0, samples.group.bind);
        pass.draw(3);
        // The camera's picture ends inside the last partial cell.
        pass.setViewport(0, 0, width / sampleSize[0], height / sampleSize[1], 0, 1);
        native.source.draw(pass, native.receivers);
        pass.end();
        // Ink stands for what the camera would show, not for the light it receives.
        e.copyTextureToTexture({ texture: samples.color }, { texture: samples.shown }, [w, h]);
        native.source.display(native.show, e, samples.views[0], samples.views[2]);
        return this.paint;
    }
    releaseSamples() {
        this.samples?.color.destroy();
        this.samples?.depth.destroy();
        this.samples?.shown.destroy();
        this.samples = undefined;
        this.paint = this.none;
    }
    dispose() {
        this.releaseSamples();
        this.empty.destroy();
        this.owners?.buffer.destroy();
        this.glass?.geometry.dispose();
        this.glass?.textures.forEach(texture => texture.destroy());
    }
}
