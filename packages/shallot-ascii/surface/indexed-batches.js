const prepare = `
struct Item {model:mat4x4f,id:vec4u,range:vec4u}
struct Args {count:u32,instances:u32,first:u32,base:i32,start:u32}
@group(0) @binding(0) var<storage,read> items:array<Item>;
@group(0) @binding(1) var<storage,read> counts:array<u32>;
@group(0) @binding(2) var<storage,read_write> commands:array<Args>;
@compute @workgroup_size(64) fn prepare(@builtin(global_invocation_id) id:vec3u){
 if(id.x>=arrayLength(&items)){return;}
 let r=items[id.x].range;
 let n=min(counts[r.x],r.z);
 commands[id.x]=Args(n-n%3u,1u,r.y,0,0u);
}`;
const vertex = `
@group(0) @binding(5) var<storage,read> packedPositions:array<vec2u>;
@group(0) @binding(6) var<storage,read> quantization:array<vec4f>;
@vertex fn indexed(@builtin(vertex_index) index:u32,
 @location(0) x:vec4f,@location(1) y:vec4f,@location(2) z:vec4f,
 @location(3) t:vec4f,@location(4) owner:vec4u)->V{
 let p=packedPositions[index];
 let local=quantization[0].xyz+quantization[1].xyz*vec3f(unpack2x16unorm(p.x),f32(p.y&65535u)/65535.0);
 let world=mat4x4f(x,y,z,t)*vec4f(local,1);
 return V(camera.clip*world,world.xyz,owner.xyw);
}`;
export class IndexedBatches {
    device;
    camera;
    formats;
    groups = new Map();
    compute;
    pipeline;
    constructor(device, camera, raster, formats) {
        this.device = device;
        this.camera = camera;
        this.formats = formats;
        this.compute = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: prepare }), entryPoint: 'prepare' } });
        const module = device.createShaderModule({ code: raster + vertex });
        this.pipeline = device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'indexed', buffers: [
                    { arrayStride: 96, stepMode: 'instance', attributes: [0, 1, 2, 3, 4].map(shaderLocation => ({
                            offset: shaderLocation * 16, shaderLocation, format: shaderLocation === 4 ? 'uint32x4' : 'float32x4'
                        })) }
                ] },
            fragment: { module, entryPoint: 'surface', targets: formats.map(format => ({ format })) },
            depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' } });
    }
    record(counts, instances) {
        const n = instances.length, d = this.device;
        const items = d.createBuffer({ size: n * 96, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        const args = d.createBuffer({ size: n * 20, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
        const bind = d.createBindGroup({ layout: this.compute.getBindGroupLayout(0),
            entries: [items, counts, args].map((buffer, binding) => ({ binding, resource: { buffer } })) });
        const enc = d.createRenderBundleEncoder({ colorFormats: [...this.formats], depthStencilFormat: 'depth32float' });
        enc.setPipeline(this.pipeline);
        const bound = instances.map(({ source: s }, i) => {
            enc.setBindGroup(0, d.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [
                    { binding: 0, resource: { buffer: this.camera } }, { binding: 5, resource: { buffer: s.positions } }, { binding: 6, resource: { buffer: s.quant } }
                ] }));
            enc.setVertexBuffer(0, items, i * 96, 96);
            enc.setIndexBuffer(s.indices, 'uint32');
            enc.drawIndexedIndirect(args, i * 20);
            return s;
        });
        return { bound, items, args, bind, bundle: enc.finish(), data: new Float32Array(n * 24) };
    }
    prepare(encoder, input) {
        const grouped = new Map();
        for (const item of input) {
            const key = item.source.counts;
            let group = grouped.get(key);
            if (!group) {
                group = [];
                grouped.set(key, group);
            }
            group.push(item);
        }
        for (const [k, g] of this.groups)
            if (!grouped.has(k)) {
                g.items.destroy();
                g.args.destroy();
                this.groups.delete(k);
            }
        if (!input.length)
            return;
        const pass = encoder.beginComputePass({ label: 'MAIN GPU indexed counts' });
        pass.setPipeline(this.compute);
        for (const [key, list] of grouped) {
            let g = this.groups.get(key);
            if (!g || g.bound.length !== list.length || list.some(({ source: s }, i) => {
                const b = g.bound[i];
                return b.positions !== s.positions || b.quant !== s.quant || b.indices !== s.indices;
            })) {
                g?.items.destroy();
                g?.args.destroy();
                g = this.record(key, list);
                this.groups.set(key, g);
            }
            const u = new Uint32Array(g.data.buffer);
            for (let i = 0; i < list.length; i++) {
                const item = list[i], s = item.source, at = i * 24;
                g.data.set(item.transform, at);
                u[at + 16] = item.domain;
                u[at + 17] = item.instance;
                u[at + 19] = item.paint ?? 0;
                u[at + 20] = s.countOffset / 4;
                u[at + 21] = s.indexBase;
                u[at + 22] = Math.min(s.capacity, s.indices.size / 4 - s.indexBase);
            }
            this.device.queue.writeBuffer(g.items, 0, g.data);
            pass.setBindGroup(0, g.bind);
            pass.dispatchWorkgroups(Math.ceil(list.length / 64));
        }
        pass.end();
    }
    draw(pass) { for (const g of this.groups.values())
        pass.executeBundles([g.bundle]); }
    dispose() { for (const g of this.groups.values()) {
        g.items.destroy();
        g.args.destroy();
    } this.groups.clear(); }
}
