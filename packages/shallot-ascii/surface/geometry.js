import { IndexedBatches } from './indexed-batches.js';
import { atlasWords } from './directional-edges.js';
import { closedShell, hasCircularRim, radialFlag } from './radial-source.js';
import { absorption } from './surface-paint.js';
/** Kinds of matter with marks of their own. */
export const matter = { plain: 0, wood: 1, foliage: 2, turf: 3, rock: 4 };
/** One triangle's word: the source's own material number and its matter. */
export const faceMaterial = (id, kind = 'plain') => (id & 65535) | (matter[kind] << 16);
// Which way round an instance sends its triangles, and through which pipeline.
// One that shows both sides is drawn once, by the pipeline that drops nothing.
const sides = { front: 0, both: 1, back: 2 };
export function physicalOwner(sourceDomain, instanceReference) {
    return { sourceDomain, instanceReference, owner: sourceDomain + '/' + instanceReference };
}
export const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const common = `
struct Camera {clip:mat4x4f,light:vec4f,extent:vec4u,eye:vec4f}
struct Instance {model:mat4x4f,lo:vec4f,hi:vec4f,mesh:vec4u,skin:vec4u,id:vec4u}
@group(0) @binding(0) var<uniform> camera:Camera;
@group(0) @binding(1) var<storage,read> objects:array<Instance>;
struct Block {object:u32,corner:u32}
// lo.w holds the sides: 0 front, 1 both, 2 back. hi.w is 1 when the bounds of
// the mesh's parts stand before its positions.
fn inside(m:mat4x4f,lo:vec3f,hi:vec3f)->bool{
 let c=m*vec4f((hi+lo)*0.5,1);
 let e=(hi-lo)*0.5;
 let r=abs(m[0])*e.x+abs(m[1])*e.y+abs(m[2])*e.z;
 return all(abs(c.xy)<=r.xy+vec2f(c.w+r.w))&&c.z+r.z>=0&&c.z-r.z<=c.w+r.w;
}
fn visible(o:Instance)->bool{
 if(o.skin.x!=0u){return true;}
 return inside(camera.clip*o.model,o.lo.xyz,o.hi.xyz);
}

`;
export const compact = common + `
@group(0) @binding(2) var<storage,read_write> blocks:array<Block>;
// drawIndirect consumes the first four words, and the last four for surfaces
// that show both sides: their blocks fill the buffer from its end. The fifth
// bounds the cull dispatch independently of retained buffer capacity and
// partial workgroups.
struct DrawPage {vertices:u32,blocks:atomic<u32>,firstVertex:u32,firstInstance:u32,liveCount:u32,
 openVertices:u32,open:atomic<u32>,openFirstVertex:u32,openFirstInstance:u32}
@group(0) @binding(3) var<storage,read_write> command:DrawPage;
@group(0) @binding(4) var<storage,read> data:array<u32>;
fn corner(at:u32)->vec3f{return bitcast<vec3f>(vec3u(data[at],data[at+1u],data[at+2u]));}
@compute @workgroup_size(64) fn emit(@builtin(global_invocation_id) tid:vec3u){
 if(tid.x>=command.liveCount){return;}
 let o=objects[tid.x];if(!visible(o)){return;}
 let count=(o.mesh.z+191u)/192u;
 // A large mesh reaches far out of the view. Leave out the parts that cannot
 // touch it. The rest keeps its order, and so does each mesh on the page:
 // where two surfaces lie in one plane, the first one drawn stays.
 let span=select(count,(count+31u)/32u,o.hi.w==1.0);
 var parts=1u;var kept=count;
 if(o.hi.w==1.0){
  let m=camera.clip*o.model;let n=(count+span-1u)/span;
  parts=0u;kept=0u;
  for(var i=0u;i<n;i++){
   let at=o.mesh.x-6u*(n-i);
   if(inside(m,corner(at),corner(at+3u))){parts|=1u<<i;kept+=min(span,count-i*span);}
  }
  if(kept==0u){return;}
 }
 var next=0u;
 if(o.lo.w==1.0){next=arrayLength(&blocks)-1u-atomicAdd(&command.open,kept);}
 else{next=atomicAdd(&command.blocks,kept);}
 for(var i=0u;i<count;i++){
  if((parts&(1u<<(i/span)))==0u){continue;}
  blocks[next]=Block(tid.x,i*192u);
  if(o.lo.w==1.0){next--;}else{next++;}
 }
}`;
const features = common + `
@group(0) @binding(2) var<storage,read> data:array<u32>;
@group(0) @binding(3) var surface:texture_2d<f32>;
@group(0) @binding(4) var owners:texture_2d<u32>;
@group(0) @binding(5) var<storage,read_write> field:array<atomic<u32>>;
var<workgroup> start:u32;
fn direction(o:Instance)->u32{
 let centre=o.model*vec4f((o.lo.xyz+o.hi.xyz)*0.5,1);
 let v=(vec4f(camera.eye.xyz-centre.xyz,0)*o.model).xyz;
 let d=v/max(dot(abs(v),vec3f(1)),0.000001);
 let folded=(1.0-abs(d.yx))*select(vec2f(-1),vec2f(1),d.xy>=vec2f(0));
 let uv=vec2u(round(clamp(select(d.xy,folded,d.z<0)*3.5+3.5,vec2f(0),vec2f(7))));
 return uv.y*8u+uv.x;
}
fn screen(p:vec4f)->vec2f{return (p.xy/p.w*vec2f(0.5,-0.5)+0.5)*vec2f(camera.extent.xy);}
@compute @workgroup_size(64) fn projectFeatures(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
 let o=objects[id.x];
 if(lane==0u){
  start=0u;
  if((o.id.w&4u)!=0u&&visible(o)){start=o.skin.y+direction(o)*384u;}
 }
 workgroupBarrier();
 if(start==0u){return;}
 let m=camera.clip*o.model;
 for(var n=lane;n<96u;n+=64u){
  let i=start-1u+n*4u;
  let info=data[i+3u];if(info==0u){continue;}
  let kind=info&3u;let rank=(info>>2u)&7u;
  let u=data[i];let v=data[i+1u];let w=data[i+2u];
  let scale=(o.hi.xyz-o.lo.xyz)/65535.0;
  let a=m*vec4f(o.lo.xyz+vec3f(vec3u(u&65535u,u>>16u,v&65535u))*scale,1);
  let b=m*vec4f(o.lo.xyz+vec3f(vec3u(v>>16u,w&65535u,w>>16u))*scale,1);
  if(min(a.w,b.w)<=0.001){continue;}
  let p=screen(a);let q=screen(b);let delta=abs(q-p);
  let len=max(delta.x,delta.y);
  if(len<select(4.0,1.75,rank>=5u)||any(max(p,q)<vec2f(0))||any(min(p,q)>=vec2f(camera.extent.xy))){continue;}
  let steps=u32(clamp(ceil(len),1.0,48.0));
  for(var j=0u;j<=steps;j++){
   let t=f32(j)/f32(steps);let pixel=vec2i(mix(p,q,t));
   if(any(pixel<vec2i(0))||any(pixel>=vec2i(camera.extent.xy))){continue;}
   let z=mix(1.0/a.w,1.0/b.w,t);
   let actual=textureLoad(surface,pixel,0).w;
   let same=all(textureLoad(owners,pixel,0).xy==o.id.xy);
   let c=vec2u(pixel)/vec2u(16,17);
   let local=vec2u(pixel)-c*vec2u(16,17);
   let offset=(c.y*camera.extent.z+c.x)*8u+min(1u,local.y/8u);
   let bit=1u<<((min(15u,local.y)%8u)/2u*8u+local.x/2u);
   if(kind==3u){
    // Protect only exposed paper between two currently visible rims.
    if(t<0.18||t>0.82||same||actual>z*0.98){continue;}
    if(any(textureLoad(owners,vec2i(p),0).xy!=o.id.xy)||any(textureLoad(owners,vec2i(q),0).xy!=o.id.xy)){continue;}
    atomicOr(&field[offset+6u],bit);continue;
   }
   if(!same||abs(z-actual)>z*select(0.022,0.045,kind==2u)){continue;}
   if(delta.y*2.0>=delta.x){atomicOr(&field[offset],bit);}
   if(delta.x*2.0>=delta.y){atomicOr(&field[offset+2u],bit);}
   if(rank>=5u){atomicOr(&field[offset+4u],bit);}
   // Only authored paths retain their ID across octahedral views.
   // Select one actual visible support point, ordered by importance
   // and then author ID. Generated contours have tile-local IDs.
   let path=info>>10u;
   if(kind==2u&&path>0u&&path<=65535u){
    let tangent=select(1u,2u,delta.x>delta.y);
    let side=min(1u,select(local.x,local.y,tangent==2u)/8u);
    let track=(tangent-1u)*2u+side;
    let middle=4+8*i32(side);
    let d=abs(vec2i(local)-select(vec2i(middle,8),vec2i(8,middle),tangent==2u));
    let proximity=15u-min(15u,u32(d.x+d.y));
    let vote=(rank<<29u)|((65535u-path)<<13u)|(proximity<<9u)|(local.y<<4u)|local.x;
    let slot=c.y*camera.extent.z+c.x;
    atomicMax(&field[camera.extent.z*camera.extent.w*8u+slot*4u+track],vote);
   }
  }
 }
}`;
/** The picture's targets: normal and distance, owner and instance, traits.
 * Every one holds at most 64 bits. Desktop chips clear a wider target pixel by
 * pixel, which took as long as drawing the scene. */
export const pictureFormats = ['rgba16float', 'rg32uint', 'r32uint'];
export const raster = common + `
@group(0) @binding(2) var<storage,read> blocks:array<Block>;
@group(0) @binding(3) var<storage,read> data:array<u32>;
@group(0) @binding(4) var<storage,read> bones:array<mat4x4f>;
struct V {@builtin(position) pos:vec4f,@location(0) world:vec3f,@location(1) @interpolate(flat) id:vec3u}
fn placed(block:Block,v:u32)->V{
 let o=objects[block.object];var corner=block.corner+v;
 if(corner>=o.mesh.z){return V(vec4f(0,0,-1,1),vec3f(0),vec3u(0));}
 if(o.lo.w==2.0){corner+=2u-2u*(corner%3u);}
 let index=data[o.mesh.y+corner];let at=o.mesh.x+3u*index;
 var p=vec4f(bitcast<vec3f>(vec3u(data[at],data[at+1u],data[at+2u])),1);
 if(o.skin.x!=0u){
  var sum=vec3f(0);
  for(var k=0u;k<o.skin.x;k++){
   let n=index*o.skin.x+k;let w=bitcast<f32>(data[o.skin.z+n]);
   if(w>0){sum+=w*(bones[o.skin.w+data[o.skin.y+n]]*p).xyz;}
  }
  p=vec4f(sum,1);
 }
 let world=o.model*p;
 var flags=0u;
 if(o.id.z!=0u){
  let index=o.id.z-1u+corner/3u;
  flags=u32(bones[index/16u][(index/4u)%4u][index%4u]);
 }
 var material=0u;
 if(o.mesh.w!=0u){material=data[o.mesh.w-1u+corner/3u];}
 return V(camera.clip*world,world.xyz,vec3u(o.id.xy,o.id.w|(flags<<8u)|(material<<12u)));
}
@vertex fn geometry(@builtin(vertex_index) v:u32,@builtin(instance_index) instance:u32)->V{return placed(blocks[instance],v);}
@vertex fn open(@builtin(vertex_index) v:u32,@builtin(instance_index) instance:u32)->V{return placed(blocks[arrayLength(&blocks)-1u-instance],v);}
struct Pixel {@location(0) surface:vec4f,@location(1) owner:vec2u,@location(2) traits:u32}
@fragment fn surface(v:V)->Pixel{
 let n=normalize(cross(dpdy(v.world),dpdx(v.world)));
 let clear=(v.id.z>>8u)&15u;
 if(clear==1u||(clear==2u&&distance(v.world,camera.eye.xyz)<camera.eye.w)){discard;}
 return Pixel(vec4f(n,v.pos.w),v.id.xy,v.id.z);
}
@fragment fn stroke(v:V)->Pixel{
 return Pixel(vec4f(0,0,0,v.pos.w),v.id.xy,v.id.z);
}`;
const usage = 0x88; // STORAGE|COPY_DST, as a number: this file also loads without a browser
const initial = new Uint32Array([192, 0, 0, 0, 0, 192, 0, 0, 0]);
const openDraw = 20;
function bounds(p) {
    const b = new Float32Array([Infinity, Infinity, Infinity, 0, -Infinity, -Infinity, -Infinity, 0]);
    for (let i = 0; i < p.length; i += 3)
        for (let k = 0; k < 3; k++) {
            const v = p[i + k];
            if (v < b[k])
                b[k] = v;
            if (v > b[k + 4])
                b[k + 4] = v;
        }
    return b;
}
// The bounds of a mesh's parts, six numbers each: at most 32 runs of blocks,
// in the order of its triangles.
export function partBounds(p, ids) {
    const count = Math.ceil(ids.length / 192), step = Math.ceil(count / 32) * 192;
    const out = new Float32Array(Math.ceil(count * 192 / step) * 6);
    for (let b = 0, at = 0; at < out.length; b += step, at += 6) {
        out.fill(Infinity, at, at + 3);
        out.fill(-Infinity, at + 3, at + 6);
        for (let c = b, end = Math.min(ids.length, b + step); c < end; c++)
            for (let k = 0; k < 3; k++) {
                const v = p[ids[c] * 3 + k];
                if (v < out[at + k])
                    out[at + k] = v;
                if (v > out[at + 3 + k])
                    out[at + 3 + k] = v;
            }
    }
    return out;
}
// Keep the number of queue submissions bounded even when the moving
// instances are interleaved with static scenery. Offsets are record indices.
class RecordWrites {
    ranges = new Uint32Array(16);
    end = 0;
    reset() { this.end = 0; }
    add(first) {
        const r = this.ranges;
        if (!this.end || (this.end < r.length && first > r[this.end - 1] + 8)) {
            r[this.end++] = first;
            r[this.end++] = first + 1;
        }
        else
            r[this.end - 1] = first + 1;
    }
    flush(queue, buffer, bytes, stride) {
        for (let i = 0; i < this.end; i += 2) {
            const offset = this.ranges[i] * stride;
            queue.writeBuffer(buffer, offset, bytes, offset, this.ranges[i + 1] * stride - offset);
        }
    }
}
export class Geometry {
    device;
    camera;
    instances = new RecordWrites();
    indexed;
    pages = [];
    meshes = new WeakMap();
    frame = 0;
    // Slices in last frame's order. A still scene repeats it exactly.
    recent = [];
    cursor = 0;
    project;
    cull;
    shown;
    draw;
    open;
    lines;
    paths = new WeakMap();
    path(g) {
        const lines = g.lines;
        let mesh = this.paths.get(lines);
        if (!mesh) {
            const positions = new Float32Array(lines.length / 4 * 3), edges = [];
            for (let i = 0; i < lines.length / 4; i++) {
                positions.set(lines.subarray(i * 4, i * 4 + 3), i * 3);
                if (i && lines[i * 4 + 3] >= 0)
                    edges.push(i - 1, i);
            }
            mesh = { positions, indices: Uint32Array.from(edges) };
            this.paths.set(lines, mesh);
        }
        return { ...mesh, owner: g.owner, sourceDomain: g.sourceDomain, instanceReference: g.instanceReference,
            worldFromSource: g.worldFromSource, revision: g.revision };
    }
    constructor(device, camera) {
        this.device = device;
        this.camera = camera;
        this.cull = device.createComputePipeline({ label: 'MAIN visible triangle blocks', layout: 'auto', compute: { module: device.createShaderModule({ code: compact }), entryPoint: 'emit' } });
        const module = device.createShaderModule({ code: raster });
        this.lines = device.createRenderPipeline({ label: 'MAIN authored paths', layout: 'auto', vertex: { module, entryPoint: 'geometry' },
            primitive: { topology: 'line-list' }, fragment: { module, entryPoint: 'stroke', targets: pictureFormats.map(format => ({ format })) },
            depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater-equal' } });
        this.shown = device.createBindGroupLayout({ label: 'MAIN complete geometry', entries: [0, 1, 2, 3, 4].map(binding => ({ binding,
                visibility: binding ? GPUShaderStage.VERTEX : GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: binding ? 'read-only-storage' : 'uniform' } })) });
        const layout = device.createPipelineLayout({ bindGroupLayouts: [this.shown] });
        const surfaces = (label, entryPoint, cullMode) => device.createRenderPipeline({ label, layout, vertex: { module, entryPoint },
            primitive: { cullMode }, fragment: { module, entryPoint: 'surface', targets: pictureFormats.map(format => ({ format })) },
            depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' } });
        this.draw = surfaces('MAIN complete geometry', 'geometry', 'back');
        this.open = surfaces('MAIN two-sided geometry', 'open', 'none');
    }
    buffer(size, label, flags = usage) { return this.device.createBuffer({ label, size: Math.max(size, 64), usage: flags }); }
    upload(g, stroke) {
        const skin = g.weightedSkin, order = this.cursor++;
        const current = (s) => s.directions === g.directionalEdges && s.materials === g.faceMaterials && s.last >= 0 && s.page.live && s.rev === g.revision && s.skin === skin?.joints && s.weightsRef === skin?.weights;
        const repeat = this.recent[order];
        if (repeat && repeat.ids === g.indices && repeat.pos === g.positions && current(repeat)) {
            repeat.last = this.frame;
            return repeat;
        }
        let variants = this.meshes.get(g.indices);
        const first = !variants;
        if (!variants) {
            variants = new WeakMap();
            this.meshes.set(g.indices, variants);
        }
        const hit = variants.get(g.positions);
        if (hit && current(hit)) {
            hit.last = this.frame;
            return this.recent[order] = hit;
        }
        // A morph keeps its topology. Rewrite its vertices where they are.
        if (hit && g.morphed && hit.rev !== g.revision && current({ ...hit, rev: g.revision })) {
            hit.closed = undefined;
            hit.parts = false;
            hit.rev = g.revision;
            hit.last = this.frame;
            hit.bounds = bounds(g.positions);
            this.device.queue.writeBuffer(hit.page.buffer, hit.start * 4, g.positions);
            hit.page.written.length = 0;
            return this.recent[order] = hit;
        }
        const palette = g.faceMaterials;
        if (palette && palette.length * 3 !== g.indices.length)
            throw Error('Face materials need one word for each triangle');
        // Parts are measured once for a mesh, not for every new shape of one that
        // moves. A mesh that was dropped for lack of use may come back.
        const parts = !stroke && !skin && !g.morphed && g.indices.length > 192 && (first || !!hit && (hit.last < 0 || !hit.page.live) && hit.rev === g.revision) ? partBounds(g.positions, g.indices) : undefined;
        const directions = g.directionalEdges;
        if (directions && (skin || stroke || directions.length !== atlasWords))
            throw Error('Invalid rigid directional source');
        const bytes = (directions?.byteLength ?? 0) + (parts?.byteLength ?? 0) + (palette?.byteLength ?? 0) + g.positions.byteLength + g.indices.byteLength + (skin ? skin.joints.byteLength + skin.weights.byteLength : 0);
        const limit = this.device.limits.maxStorageBufferBindingSize;
        if (bytes > limit)
            throw Error('Mesh exceeds the adapter storage binding size');
        let page = this.pages.find(p => p.stroke === stroke && p.free.some(range => range.size >= bytes));
        if (!page) {
            const capacity = Math.min(limit, Math.max(bytes, stroke ? 1 << 20 : 16 << 20));
            page = { stroke, buffer: this.buffer(capacity, 'MAIN mesh page'), free: [{ offset: 0, size: capacity }], allocations: new Set(), items: [], slices: [], written: [], live: 1, frame: 0, capacity: 0, blocks: 0, poses: 0,
                command: this.buffer(initial.byteLength, 'MAIN visible blocks', usage | GPUBufferUsage.INDIRECT), bytes: new ArrayBuffer(0), palette: new Float32Array(0) };
            this.pages.push(page);
        }
        const slot = page.free.findIndex(range => range.size >= bytes);
        const range = page.free[slot];
        // The allocation owns every stream, including any atlas before the
        // positions. Shader addresses are word offsets into those streams.
        const byteOffset = range.offset;
        let cursor = byteOffset;
        range.offset += bytes;
        range.size -= bytes;
        if (!range.size)
            page.free.splice(slot, 1);
        const put = (data) => {
            const start = cursor;
            this.device.queue.writeBuffer(page.buffer, start, data);
            cursor += data.byteLength;
            return start / 4;
        };
        // Skinned vertices move after upload, and strokes have no faces.
        const box = bounds(g.positions);
        const radial = !stroke && !skin && !g.morphed && !directions && hasCircularRim(g.positions, g.indices, box);
        const slice = { radial, page, directions, edgeOffset: directions ? put(directions) + 1 : 0, parts: !!parts && put(parts) >= 0, materials: palette, last: this.frame, byteOffset, bytes, start: put(g.positions), indices: put(g.indices), joints: skin ? put(skin.joints) : 0, weights: skin ? put(skin.weights) : 0, palette: palette ? put(palette) + 1 : 0, bounds: box, rev: g.revision, pos: g.positions, ids: g.indices, skin: skin?.joints, weightsRef: skin?.weights };
        variants.set(g.positions, slice);
        page.allocations.add(slice);
        return this.recent[order] = slice;
    }
    encode(encoder, geometry, colors, depth, field, layer, extra) {
        this.frame++;
        this.cursor = 0;
        for (const page of this.pages) {
            page.hasAtlas = false;
            page.items.length = page.slices.length = 0;
        }
        const append = (g, stroke) => {
            const s = this.upload(g, stroke);
            s.page.frame = this.frame;
            if (s.edgeOffset)
                s.page.hasAtlas = true;
            s.page.items.push(g);
            s.page.slices.push(s);
        };
        const indexed = [];
        for (const g of geometry) {
            if (g.indexed) {
                indexed.push({ source: g.indexed, transform: g.worldFromSource ?? identity, domain: g.sourceDomain, instance: g.instanceReference, paint: g.unlit ? absorption(g.albedo, g.diffuse, true) : 0 });
                continue;
            }
            if (g.indices.length >= 3)
                append(g, false);
            if (g.lines?.length && !g.cameraCleared?.includes(1))
                append(this.path(g), true);
        }
        this.recent.length = Math.min(this.recent.length, this.cursor);
        if (indexed.length)
            this.indexed ??= new IndexedBatches(this.device, this.camera, raster, pictureFormats);
        this.indexed?.prepare(encoder, indexed);
        const pass = encoder.beginComputePass({ label: 'MAIN instance visibility and block allocation' });
        pass.setPipeline(this.cull);
        for (const p of this.pages) {
            const n = p.items.length;
            if (!n)
                continue;
            let total = 0, bones = 0;
            for (const g of p.items) {
                total += Math.ceil(g.indices.length / 192);
                bones += (g.weightedSkin?.partCount ?? 0) + Math.ceil((g.cameraCleared?.length ?? 0) / 16);
            }
            if (n > p.capacity || total > p.blocks || bones > p.poses) {
                p.capacity = Math.max(p.capacity, Math.ceil(n * 1.25));
                p.blocks = Math.max(p.blocks, Math.ceil(total * 1.25));
                p.poses = Math.max(p.poses, bones, 1);
                p.objects?.destroy();
                p.work?.destroy();
                p.bones?.destroy();
                p.written.length = 0;
                p.bytes = new ArrayBuffer(p.capacity * 144);
                p.palette = new Float32Array(p.poses * 16);
                p.objects = this.buffer(p.bytes.byteLength, 'MAIN instance transforms');
                p.work = this.buffer(p.blocks * 8, 'MAIN triangle blocks');
                p.bones = this.buffer(p.palette.byteLength, 'MAIN live skin palettes');
                const group = (layout, buffers) => this.device.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
                p.cull = group(this.cull.getBindGroupLayout(0), [this.camera, p.objects, p.work, p.command, p.buffer]);
                p.draw = group(p.stroke ? this.lines.getBindGroupLayout(0) : this.shown, [this.camera, p.objects, p.work, p.buffer, p.bones]);
            }
            const f = new Float32Array(p.bytes), u = new Uint32Array(p.bytes);
            const writes = this.instances;
            writes.reset();
            let joint = 0;
            for (let i = 0; i < n; i++) {
                const g = p.items[i], s = p.slices[i], at = i * 36, skin = g.weightedSkin;
                // Only a mesh that no program deforms can use its source shell.
                // The topology certificate lives on this exact uploaded revision.
                const shell = g.rigid && !p.stroke && !skin && !g.morphed && !g.cameraCleared &&
                    !s.edgeOffset && !s.radial && g.surface !== 'liquid' ? (s.closed ??= closedShell(s.pos, s.ids, s.bounds)) : 0;
                const flags = (shell | (p.stroke ? 2 : g.surface === 'liquid' ? 1 : 0) | (s.edgeOffset ? 4 : 0) | (s.radial ? radialFlag : 0) | (g.surface === 'liquid' ? 0 : absorption(g.albedo, g.diffuse, g.unlit))) >>> 0;
                // Palette contents animate independently of their binding. A change in
                // the number of preceding bones or clearance masks relocates the binding.
                const boneBase = skin ? joint : 0;
                if (skin) {
                    writePalette(skin, p.palette, joint);
                    joint += skin.partCount;
                }
                const clearance = g.cameraCleared ? joint * 16 + 1 : 0;
                if (g.cameraCleared) {
                    if (g.cameraCleared.length * 3 !== g.indices.length)
                        throw Error('Clearance requires one flag per original triangle');
                    p.palette.set(g.cameraCleared, joint * 16);
                    joint += Math.ceil(g.cameraCleared.length / 16);
                }
                const pose = g.worldFromSource ?? identity, shown = p.stroke ? 0 : sides[g.faces ?? 'both'];
                if (p.written[i] === s && u[at + 32] === g.sourceDomain && u[at + 33] === g.instanceReference &&
                    u[at + 34] === clearance && u[at + 35] === flags && f[at + 19] === shown && u[at + 28] === (skin?.influences ?? 0) && u[at + 31] === boneBase) {
                    let k = 0;
                    while (k < 16 && f[at + k] === pose[k])
                        k++;
                    if (k === 16)
                        continue;
                    for (; k < 16; k++)
                        f[at + k] = pose[k];
                }
                else {
                    p.written[i] = s;
                    f.set(pose, at);
                    f.set(s.bounds, at + 16);
                    f[at + 19] = shown;
                    f[at + 23] = s.parts ? 1 : 0;
                    u[at + 24] = s.start;
                    u[at + 25] = s.indices;
                    u[at + 26] = g.indices.length;
                    u[at + 27] = s.palette;
                    u[at + 28] = skin?.influences ?? 0;
                    u[at + 29] = s.edgeOffset || s.joints;
                    u[at + 30] = s.weights;
                    u[at + 31] = boneBase;
                    u[at + 32] = g.sourceDomain;
                    u[at + 33] = g.instanceReference;
                    u[at + 34] = clearance;
                    u[at + 35] = flags;
                }
                writes.add(i);
            }
            if (n < p.written.length)
                p.written.length = n;
            const q = this.device.queue;
            writes.flush(q, p.objects, p.bytes, 144);
            if (joint)
                q.writeBuffer(p.bones, 0, p.palette, 0, joint * 16);
            initial[4] = n;
            q.writeBuffer(p.command, 0, initial);
            pass.setBindGroup(0, p.cull);
            pass.dispatchWorkgroups(Math.ceil(n / 64));
        }
        pass.end();
        const load = layer?.index ? 'load' : 'clear';
        const render = encoder.beginRenderPass({ label: 'MAIN resident geometry', colorAttachments: colors.map(view => ({ view, loadOp: load, storeOp: 'store', clearValue: [0, 0, 0, 0] })), depthStencilAttachment: { view: depth, depthLoadOp: load, depthClearValue: 0, depthStoreOp: 'store' } });
        // A disjoint reverse-Z interval per camera preserves the world outside
        // the view model while allowing every foreground pixel to cover it.
        if (layer)
            render.setViewport(0, 0, layer.width, layer.height, layer.index / layer.count, (layer.index + 1) / layer.count);
        for (const pipeline of [this.draw, this.open, this.lines]) {
            render.setPipeline(pipeline);
            for (const p of this.pages)
                if (p.stroke === (pipeline === this.lines) && p.items.length) {
                    render.setBindGroup(0, p.draw);
                    render.drawIndirect(p.command, pipeline === this.open ? openDraw : 0);
                }
        }
        this.indexed?.draw(render);
        extra?.(render);
        render.end();
        if (!layer?.index)
            encoder.clearBuffer(field);
        // The field and both owner views share a resize lifetime. Reuse the
        // projection bindings until either that field or the instance pool moves.
        let projection;
        for (const p of this.pages) {
            if (!p.items.length || !p.hasAtlas)
                continue;
            const pipeline = this.project ??= this.device.createComputePipeline({ label: 'MAIN sparse visible features', layout: 'auto',
                compute: { module: this.device.createShaderModule({ code: features }), entryPoint: 'projectFeatures' } });
            if (!projection) {
                projection = encoder.beginComputePass({ label: 'MAIN project directional atlas' });
                projection.setPipeline(pipeline);
            }
            if (!p.projection || p.projection.objects !== p.objects || p.projection.field !== field) {
                p.projection = { objects: p.objects, field, group: this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
                            { binding: 0, resource: { buffer: this.camera } }, { binding: 1, resource: { buffer: p.objects } },
                            { binding: 2, resource: { buffer: p.buffer } }, { binding: 3, resource: colors[0] },
                            { binding: 4, resource: colors[1] }, { binding: 5, resource: { buffer: field } },
                        ] }) };
            }
            projection.setBindGroup(0, p.projection.group);
            projection.dispatchWorkgroups(p.items.length);
        }
        projection?.end();
        this.pages = this.pages.filter(p => { if (this.frame - p.frame < 30) {
            if (this.frame % 15 === 0)
                this.collect(p);
            return true;
        } this.retire(p); return false; });
    }
    collect(p) {
        let changed = false;
        for (const s of p.allocations) {
            if (this.frame - s.last < 30)
                continue;
            s.last = -1;
            p.allocations.delete(s);
            p.free.push({ offset: s.byteOffset, size: s.bytes });
            changed = true;
        }
        if (!changed)
            return;
        p.free.sort((a, b) => a.offset - b.offset);
        let tail = 0;
        for (const range of p.free) {
            const last = p.free[tail - 1];
            if (last && last.offset + last.size === range.offset)
                last.size += range.size;
            else
                p.free[tail++] = range;
        }
        p.free.length = tail;
    }
    retire(p) { p.live = 0; p.allocations.clear(); p.items.length = p.slices.length = p.written.length = 0; for (const b of [p.buffer, p.objects, p.work, p.bones, p.command])
        b?.destroy(); }
    dispose() { this.indexed?.dispose(); this.pages.forEach(p => this.retire(p)); this.pages = []; }
}
const mat4 = {
    invert(out, a) {
        const rows = Array.from({ length: 4 }, (_, i) => Array.from({ length: 8 }, (_, j) => j < 4 ? a[j * 4 + i] : Number(j - 4 === i)));
        for (let k = 0; k < 4; k++) {
            let pivot = k;
            for (let i = k + 1; i < 4; i++)
                if (Math.abs(rows[i][k]) > Math.abs(rows[pivot][k]))
                    pivot = i;
            const r = rows[pivot];
            rows[pivot] = rows[k];
            rows[k] = r;
            const d = r[k];
            if (!d)
                return false;
            for (let j = 0; j < 8; j++)
                r[j] = r[j] / d;
            for (let i = 0; i < 4; i++)
                if (i !== k) {
                    const s = rows[i], f = s[k];
                    for (let j = 0; j < 8; j++)
                        s[j] = s[j] - f * r[j];
                }
        }
        for (let i = 0; i < 16; i++)
            out[i] = rows[i % 4][4 + (i >> 2)];
        return true;
    },
    multiply(out, a, b) {
        for (let i = 0; i < 16; i++) {
            const r = i % 4, c = i - r;
            out[i] = a[r] * b[c] + a[r + 4] * b[c + 1] + a[r + 8] * b[c + 2] + a[r + 12] * b[c + 3];
        }
    }
};
const inverseBind = new WeakMap();
function writePalette(s, out, joint) {
    let inv = inverseBind.get(s.bindPalette);
    if (!inv) {
        inv = new Float32Array(s.partCount * 16);
        for (let i = 0; i < s.partCount * 16; i += 16)
            if (!mat4.invert(inv.subarray(i, i + 16), s.bindPalette.subarray(i, i + 16)))
                throw Error('Singular bind pose');
        inverseBind.set(s.bindPalette, inv);
    }
    for (let i = 0; i < s.partCount * 16; i += 16)
        mat4.multiply(out.subarray(joint * 16 + i, joint * 16 + i + 16), s.palette.subarray(i, i + 16), inv.subarray(i, i + 16));
}
