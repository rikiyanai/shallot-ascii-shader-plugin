import type {PhaseGeometryDraw} from '@dylanebert/shallot/rendering';
import {bindGroupSource,renderPipelineSource} from '@dylanebert/shallot/runtime';
import {fieldStage,type FieldStage} from './field-stage.ts';
import {compileBoundPipeline,boundView,BOUND_ACCUM_BYTES,BOUND_CARRIER_SIZE,mergeNativeBounds,compileNativeBoundCompute,type NativeBoundCompute} from './a3-bound-compiler.ts';
import {SOURCE_POSE_BYTES} from './b1-source-pose.ts';

export const FIELD_FORMATS:readonly GPUTextureFormat[]=['r32float','rg16float','rg32float','rg32uint','rgba16float'];
/** SURFACE FACE IDENTITY (SurfaceField.faces, rg32uint, location 5 of the same
 * replay; the five FIELD_FORMATS targets are unchanged).
 * x: the front-most fragment's SOURCE FACE (bits 0..30: the triangle's index
 * in its draw from the draw's first index = the source's face f =
 * indices[3f..3f+2], the part graph's face) and bit 31 set when that
 * triangle is drawn counter-clockwise on the screen (front_facing taken
 * relative to the pipeline's own frontFace). NONE: no surface fragment
 * (cleared). UNREADABLE: the front-most fragment came from a draw whose face
 * is not read exactly (not a corner replay, see appendAll's CONTRACT), or
 * the device has no room for the target: region support is MISSING there,
 * never inferred. The owner field still names the object.
 * y: f32 bits of the pixel's SOURCE HEIGHT, the part graph's height function
 * (mesh-part-graph heights: dot(rest position - origin, axis) of the source's
 * one part graph, linear on each source triangle) interpolated
 * perspective-correct from the triangle's corner heights (the source's
 * soft-run map v10 corner-height table), so a pose or deformation never moves
 * it; SURFACE_HEIGHT_NONE when the source has no corner-height table.
 * HONEST LIMIT: the cut against a section level is evaluated in f32 (corner
 * heights, the level word, rasterizer interpolation), so a pixel within f32
 * rounding of a section line is classified by the half-open tie rule of the
 * region tables (lo <= h < hi: the upper region owns the exact level), not by
 * the f64 section; no threshold is involved. */
export const SURFACE_FACE_NONE=0xffffffff,SURFACE_FACE_UNREADABLE=0xfffffffe,SURFACE_FACE_CCW=0x80000000,SURFACE_HEIGHT_NONE=0xffffffff;
/** The face target costs 8 more bytes per sample over FIELD_FORMATS' 32. */
export const SURFACE_FACE_ATTACHMENT_BYTES=40;
/** A recorded DrawIndexedIndirect record (binding 0: an exact aligned view of
 * the record; word 22 its word inside the view) selects which of the draw's
 * two pre-encoded draws is non-empty. Parameter words: 26 the index view's
 * first element relative to its aligned start, 37 the view's element count.
 * When the record's [first, first + count) lies inside the view: corner replay
 * (24 first element, 25 base vertex; DrawIndirect 28..31 [count, instances,
 * 0, first instance]) and an empty recorded draw; else the corner draw is
 * empty and the recorded draw (DrawIndexedIndirect 32..36, the record's own
 * words) draws exactly as recorded. Never a truncated or capped count. */
const CORNER_DRAW_SHADER=/* wgsl */`
@group(0) @binding(0) var<storage,read> mainRecorded:array<u32>;
@group(0) @binding(1) var<storage,read_write> mainCornerParameters:array<u32>;
@compute @workgroup_size(1) fn mainCornerDraw(){
 let at=mainCornerParameters[22];
 let count=mainRecorded[at];let instances=mainRecorded[at+1u];let first=mainRecorded[at+2u];let base=mainRecorded[at+3u];let firstInstance=mainRecorded[at+4u];
 let element=mainCornerParameters[26];let span=mainCornerParameters[37];
 let inside=element<=span&&first<=span-element&&count<=span-element-first;
 mainCornerParameters[24]=select(0u,element+first,inside);mainCornerParameters[25]=base;
 mainCornerParameters[28]=select(0u,count,inside);mainCornerParameters[29]=instances;mainCornerParameters[30]=0u;mainCornerParameters[31]=firstInstance;
 mainCornerParameters[32]=select(count,0u,inside);mainCornerParameters[33]=instances;mainCornerParameters[34]=first;mainCornerParameters[35]=base;mainCornerParameters[36]=firstInstance;
 let safe=inside&&(instances==0u||count<=0xffffffffu/max(instances,1u));let total=select(0u,count,safe)*instances;let groups=total/64u+select(0u,1u,total%64u!=0u);
 mainCornerParameters[40]=min(groups,65535u);mainCornerParameters[41]=(groups+65534u)/65535u;mainCornerParameters[42]=1u;
 mainCornerParameters[44]=select(count,0u,safe);mainCornerParameters[45]=instances;mainCornerParameters[46]=first;mainCornerParameters[47]=base;mainCornerParameters[48]=firstInstance;
}`;
/** Optional attachment authority, supplied only by a producer whose actual
 * vertex stage is this source/model transform. Arbitrary material deformation
 * must not borrow an ECS/rest transform as if it posed the rendered surface. */
export interface SurfaceAttachment {
 readonly source:readonly [number,number];
 readonly worldFromSource:Float32Array;readonly sourceFromWorld:Float32Array;
}
export interface SurfaceField {
 readonly bounds:GPUBuffer;
 readonly poses?:GPUBuffer;
 readonly width:number;readonly height:number;
 /** Native fragment depth, oct normal, exact UV, exact source/owner, HDR RGBA. */
 readonly textures:readonly GPUTexture[];
 /** Primary raster owns native radiance; bitset word 0 is its format marker. */
 readonly primary?:true;readonly emissiveCoverage?:GPUBuffer;
 readonly worldFromClip:Float32Array;
 readonly attachments?:readonly SurfaceAttachment[];
 readonly sources:ReadonlyMap<number,{readonly kind:'entity'|'producer-row'|'mixed';readonly hasUV:boolean;readonly stage:PhaseGeometryDraw['stage']}>;
 /** Source face identity and source height (SURFACE_FACE_*), rg32uint, same
  * size. Absent on a field this owner did not write (bind a texel of
  * [SURFACE_FACE_UNREADABLE, SURFACE_HEIGHT_NONE]: support MISSING). */
 readonly faces?:GPUTexture;
 /** 'corner-replay': written by the replay; 'unreadable': every texel is
  * UNREADABLE (the device cannot hold the sixth target). */
 readonly faceIdentity?:'corner-replay'|'unreadable';
}
interface Compiled {pipeline:GPURenderPipeline;stage:FieldStage;groups:Map<number,WeakMap<GPUBindGroup,GPUBindGroup>>}
type AnyCompiled=Compiled|(NativeBoundCompute&{groups:Map<number,WeakMap<GPUBindGroup,GPUBindGroup>>});
interface Resident {width:number;height:number;textures:GPUTexture[];depth:GPUTexture;users:number;primary:boolean;coverage?:GPUBuffer;faces:GPUTexture;bounds:GPUBuffer;poses:GPUBuffer}
/** One replayed draw: as recorded, a direct corner replay, or an indirect
 * one (both pre-encoded draws; the record conversion picks the non-empty one). */
interface Replay {draw:PhaseGeometryDraw;recorded:Compiled;slot:Slot;bound?:Compiled;boundCompute?:(NativeBoundCompute&{groups:Map<number,WeakMap<GPUBindGroup,GPUBindGroup>>});junctions?:GPUBuffer;boundIndex?:GPUBufferBinding;corner?:{compiled:Compiled;view:GPUBufferBinding;heights?:GPUBuffer;indirect:boolean}}
/** One replayed draw's resident parameters and the bind groups over them, kept while the buffers they name stay. */
interface Slot {params:GPUBuffer;words:Uint32Array;boundParams:GPUBuffer;boundWords:Uint32Array;indirect:boolean;convert?:{group:GPUBindGroup;record:GPUBufferBinding};
 groups:Map<AnyCompiled,{group:GPUBindGroup;coverage?:GPUBuffer;bounds?:GPUBuffer;poses?:GPUBuffer;junctions?:GPUBuffer;view?:GPUBufferBinding;heights?:GPUBuffer}>}
const alignDown=(value:number,alignment:number)=>Math.floor(value/alignment)*alignment;

/** The same plugin observes native draws from standard materials, procedural
 * GPU meshes, and custom render phases. No example/asset name selects a path.
 * Fields preserve source identities and fragment behavior for the construction
 * stage. They are not themselves the published drawing.
 */
export class SurfaceFields {
 private readonly computeBounds=new WeakMap<object,AnyCompiled|null>();
 private readonly boundPipelines=new WeakMap<object,Compiled>();
 private readonly boundTarget:GPUTexture;
 private readonly pipelines=new WeakMap<object,Compiled>();
 private readonly primaryPipelines=new WeakMap<object,Compiled>();
 /** The same, compiled for corner replay (FieldStage.corners may still be
  * false: that stage's budget does not fit, so the draw replays as recorded). */
 private readonly cornerPipelines=new WeakMap<object,Compiled>();
 private readonly primaryCornerPipelines=new WeakMap<object,Compiled>();
 private cornerDraw?:GPUComputePipeline;
 /** Per immutable soft-run map: its corner-height section on the GPU (null:
  * none). Uploaded once per map words. */
 private emptyHeights?:GPUBuffer;
 /** The face target fits the device's color attachment budget. */
 private readonly faceTarget:boolean;
 private resident?:Resident;private retired:Resident[]=[];
 /** Replay slots by draw identity (indirect record or index range; repeats take that identity's next slot). */
 private readonly slots=new Map<string,{epoch:number;used:number;list:Slot[]}>();private epoch=1;
 private readonly retained=new Map<readonly GPUTexture[],Resident>();
 private readonly producerDomains=new WeakMap<object,Map<string,number>>();
 private readonly identities=new WeakMap<object,number>();private nextIdentity=0;private nextDomain=0x40000000;
 constructor(private readonly device:GPUDevice){this.faceTarget=device.limits.maxColorAttachmentBytesPerSample>=SURFACE_FACE_ATTACHMENT_BYTES;this.boundTarget=device.createTexture({label:'MAIN A3 point fold',size:[BOUND_CARRIER_SIZE,BOUND_CARRIER_SIZE],format:'r8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT});}
 begin(encoder:GPUCommandEncoder,width:number,height:number,worldFromClip:Float32Array,options:{primary?:boolean;clearValue?:GPUColor}={}):SurfaceField{
  const primary=options.primary===true;
  if(!this.resident||this.resident.width!==width||this.resident.height!==height||this.resident.primary!==primary||this.resident.users>0){
   const reuse=this.retired.findIndex(r=>r.users===0&&r.width===width&&r.height===height&&r.primary===primary);
   const available=reuse<0?undefined:this.retired.splice(reuse,1)[0];
   if(this.resident)this.retired.push(this.resident);
   if(available)this.resident=available;
   else{
   const textures=FIELD_FORMATS.map((format,i)=>this.device.createTexture({label:`MAIN native field ${i}`,size:[width,height],format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_SRC}));
   let coverage:GPUBuffer|undefined;
   if(primary){
    coverage=this.device.createBuffer({label:'MAIN primary emissive bitset',size:4+Math.ceil(width*height/32)*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,mappedAtCreation:true});
    new Uint32Array(coverage.getMappedRange())[0]=1;coverage.unmap();
   }
   const faces=this.device.createTexture({label:'MAIN native field source face',size:[width,height],format:'rg32uint',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_SRC});
   this.resident={width,height,textures,primary,coverage,depth:this.device.createTexture({label:'MAIN field visibility',size:[width,height],format:'depth32float',usage:GPUTextureUsage.RENDER_ATTACHMENT}),users:0,faces,bounds:this.device.createBuffer({label:'MAIN A3 current posed bounds',size:BOUND_ACCUM_BYTES+SOURCE_POSE_BYTES,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST}),poses:this.device.createBuffer({label:'MAIN B1 native source junctions',size:SOURCE_POSE_BYTES,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST})};
   this.retained.set(textures,this.resident);
   // Without room for the sixth target the face field is never written: it
   // reads UNREADABLE everywhere, once, for this texture's life.
   if(!this.faceTarget){const pass=encoder.beginRenderPass({label:'MAIN unreadable source face field',colorAttachments:[{view:faces.createView(),loadOp:'clear',storeOp:'store',clearValue:[SURFACE_FACE_UNREADABLE,SURFACE_HEIGHT_NONE,0,0]}]});pass.end();}
   }
  }
  const r=this.resident;
  encoder.clearBuffer(r.bounds);
  encoder.clearBuffer(r.poses);
  if(r.coverage)encoder.clearBuffer(r.coverage,4);
  const clear=encoder.beginRenderPass({label:'MAIN clear current native fields',colorAttachments:[...r.textures.map((texture,i)=>({view:texture.createView(),loadOp:'clear' as const,storeOp:'store' as const,clearValue:i===4&&primary?options.clearValue??[0,0,0,0]:[0,0,0,0]})),...(this.faceTarget?[{view:r.faces.createView(),loadOp:'clear' as const,storeOp:'store' as const,clearValue:[SURFACE_FACE_NONE,SURFACE_HEIGHT_NONE,0,0]}]:[])],depthStencilAttachment:{view:r.depth.createView(),depthLoadOp:'clear',depthStoreOp:'store',depthClearValue:0}});clear.end();
  return {width,height,textures:r.textures,bounds:r.bounds,poses:r.poses,primary:primary?true:undefined,emissiveCoverage:r.coverage,worldFromClip:new Float32Array(worldFromClip),sources:new Map(),faces:r.faces,faceIdentity:this.faceTarget?'corner-replay':'unreadable'};
 }
 private slot(draw:PhaseGeometryDraw):Slot{
  const a=draw.arguments,owner=draw.index?.buffer??(typeof a[0]==='object'&&a[0]!==null?a[0]:draw.recipe??draw.pipeline);
  const key=`${this.identity(owner as object)}/${draw.stage}/${a.map(v=>typeof v==='number'?v:'').join(',')}`;
  let held=this.slots.get(key);if(!held){held={epoch:0,used:0,list:[]};this.slots.set(key,held);}
  if(held.epoch!==this.epoch){held.epoch=this.epoch;held.used=0;}
  let slot=held.list[held.used++];
  if(!slot){slot={params:this.device.createBuffer({label:'MAIN native field source/view',size:256,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.STORAGE|GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_DST}),words:new Uint32Array(0),boundParams:this.device.createBuffer({label:'MAIN A3 native viewport',size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),boundWords:new Uint32Array(0),indirect:false,groups:new Map()};held.list.push(slot);}
  return slot;
 }
 private identity(object:object):number{let id=this.identities.get(object);if(id===undefined){id=++this.nextIdentity;this.identities.set(object,id);}return id;}
 private bound(key:object,source:NonNullable<ReturnType<typeof renderPipelineSource>>,stage:FieldStage):Compiled{
  let c=this.boundPipelines.get(key);if(c)return c;
  if(!stage.pose)throw Error('A3 native source has no callable pose');
  c={...compileBoundPipeline(this.device,stage.pose,source.descriptor.vertex.buffers),groups:new Map()};
  this.boundPipelines.set(key,c);return c;
 }
 private boundCompute(key:object,stage:FieldStage):Replay['boundCompute']{
  if(!this.computeBounds.has(key)){const c=stage.pose&&compileNativeBoundCompute(this.device,stage.pose);this.computeBounds.set(key,c?{...c,groups:new Map()}:null);}
  return this.computeBounds.get(key) as Replay['boundCompute'];
 }
 private domain(draw:PhaseGeometryDraw):number{
  const sources=this.producerDomains.get(draw.renderer)??new Map<string,number>();this.producerDomains.set(draw.renderer,sources);
  const args=draw.arguments.map(value=>typeof value==='number'?value:this.identity(value)).join('/');
  const key=[draw.stage,draw.stableId,draw.stablePart,this.identity((draw.recipe??draw.pipeline)!),draw.index?this.identity(draw.index.buffer):0,...draw.vertices.map(v=>`${v.slot}:${this.identity(v.buffer)}:${v.offset}`),args].join('/');
  let id=sources.get(key);if(id===undefined){id=++this.nextDomain;if(id>=0x60000000)throw Error('Native field source capacity exhausted');sources.set(key,id);}return id;
 }
 private compile(pipelines:WeakMap<object,Compiled>,key:object,source:NonNullable<ReturnType<typeof renderPipelineSource>>,emissive:boolean,screen:boolean,primary:boolean,corners:boolean):Compiled{
  let compiled=pipelines.get(key);if(compiled)return compiled;
  const faces=this.faceTarget,formats=faces?[...FIELD_FORMATS,'rg32uint' as const]:FIELD_FORMATS;
  const stage=fieldStage(source.vertexCode,source.fragmentCode!,source.descriptor.vertex.entryPoint,source.descriptor.fragment!.entryPoint,emissive,primary,
   faces?{faces:true,corners,clockwise:source.descriptor.primitive?.frontFace==='cw',vertexStorage:Math.min(this.device.limits.maxStorageBuffersPerShaderStage,(this.device.limits as unknown as {maxStorageBuffersInVertexStage?:number}).maxStorageBuffersInVertexStage??Infinity),vertexUniforms:this.device.limits.maxUniformBuffersPerShaderStage,interStage:this.device.limits.maxInterStageShaderVariables}:undefined);
  const vertex=this.device.createShaderModule({label:'MAIN native source vertex',code:stage.vertex}),fragment=this.device.createShaderModule({label:'MAIN native source fragment',code:stage.fragment});
  const depth=source.descriptor.depthStencil;
  const pipeline=this.device.createRenderPipeline({label:'MAIN native surface/field input',layout:'auto',vertex:{...source.descriptor.vertex,module:vertex,entryPoint:'mainFieldVertex'},fragment:{...source.descriptor.fragment!,module:fragment,entryPoint:'mainFieldFragment',targets:formats.map((format,i)=>primary?
    i===4?{...Array.from(source.descriptor.fragment!.targets)[0]!,format}:
     {format,...(emissive||screen?{writeMask:0}:{})}:
    !emissive?{format}:i===4?{format,writeMask:GPUColorWrite.ALPHA,blend:{color:{srcFactor:'zero',dstFactor:'one',operation:'add'},alpha:{srcFactor:'one',dstFactor:'one',operation:'add'}}}:{format,writeMask:0})},primitive:source.descriptor.primitive,
   // Native equal-depth forward draws were preceded by the engine's prepass.
   // This independent field has its own visibility buffer, populated here.
   // A draw the engine does not write to depth (lines, gizmos) is an overlay: pushed back, it is recorded
   // only where it stands free of every surface. A grid line lying on a floor is the floor's texture.
   depthStencil:{format:'depth32float',depthCompare:screen&&!depth?'always':!depth||depth.depthCompare==='equal'?'greater-equal':depth.depthCompare,depthWriteEnabled:emissive||screen?false:!depth||depth.depthCompare==='equal'?true:depth.depthWriteEnabled,
    ...(depth?.depthWriteEnabled===false&&!emissive&&!screen?{depthBias:-256,depthBiasSlopeScale:-4}:{depthBias:depth?.depthBias,depthBiasSlopeScale:depth?.depthBiasSlopeScale,depthBiasClamp:depth?.depthBiasClamp})},multisample:{count:1}});
  compiled={pipeline,stage,groups:new Map()};pipelines.set(key,compiled);return compiled;
 }
 /** The legal storage view of an index range [byteStart, byteEnd): offset
  * aligned down to the device's storage offset alignment, size rounded up to
  * whole words; undefined when that view leaves the buffer or exceeds the
  * binding limit (or the range is empty). */
 private indexView(buffer:GPUBuffer,byteStart:number,byteEnd:number):{offset:number;size:number}|undefined{
  if(!(byteEnd>byteStart))return;
  const offset=alignDown(byteStart,this.device.limits.minStorageBufferOffsetAlignment),size=Math.ceil((byteEnd-offset)/4)*4;
  return offset+size<=buffer.size&&size<=this.device.limits.maxStorageBufferBindingSize?{offset,size}:undefined;
 }
 /** One ordered field pass owns the complete draw list. Reopening five
  * attachments for every mesh forced a full tile store/load per source.
  *
  * FACE IDENTITY CONTRACT (with the face target; FieldStage.corners). EXACT
  * identity (corner replay: the same native vertex function on the same
  * vertex ids and instances, drawn non-indexed, face = corner / 3) for a draw
  * that is: matched to a source domain; not a screen effect and not emissive
  * (additive); draw-indexed or draw-indexed-indirect; a triangle-list; with no
  * vertex buffers; whose native vertex stage reads @builtin(vertex_index) and
  * no @location input; whose index buffer (and indirect buffer) has STORAGE
  * usage; whose replay fits the device's budgets (field-stage FIT RULE:
  * native vertex uniform-buffer slots (uniform buffers + external textures)
  * + 1 <= maxUniformBuffersPerShaderStage, native
  * vertex storage buffers + 2 <= maxStorageBuffersPerShaderStage and the
  * vertex-stage storage limit when the device has one, and the inter-stage
  * rule with clip distances and fragment builtins; no texture, sampler,
  * storage texture, group or dynamic binding is added); and whose index
  * range has a legal storage view: direct, the
  * draw's own byte range (offset aligned down to the device's alignment,
  * size rounded up to whole words, inside the buffer and the binding limit);
  * indirect, a window from the index binding's offset (aligned down) to the
  * end of its range, floored to whole words and clamped to the binding limit,
  * with the record itself bound as an exact aligned view, and the record's
  * [first, first + count) proven inside that window ON THE GPU before the
  * corner draw is non-empty. Every other draw, and an indirect draw whose
  * range is outside its window, executes the ORIGINAL replay (indexed, its
  * own record, the five fields exactly as before) and writes UNREADABLE
  * identity: support MISSING, never a truncated draw, a capped count or an
  * out-of-range index read. */
 appendAll(encoder:GPUCommandEncoder,field:SurfaceField,draws:Iterable<{draw:PhaseGeometryDraw;sourceDomain?:number;heights?:{buffer:GPUBuffer;corners:number};junctions?:{buffer:GPUBuffer;vertexBase:number}}>):void{
  const resident=this.retained.get(field.textures);if(!resident)throw Error('Cannot append to a retired native field');
  const faces=this.faceTarget,primary=field.primary===true;
  const open=()=>encoder.beginRenderPass({label:'MAIN exact native fragment field',colorAttachments:[...field.textures.map(texture=>({view:texture.createView(),loadOp:'load' as const,storeOp:'store' as const})),...(faces?[{view:resident.faces.createView(),loadOp:'load' as const,storeOp:'store' as const}]:[])],depthStencilAttachment:{view:resident.depth.createView(),depthLoadOp:'load',depthStoreOp:'store'}});
  // Every indirect corner draw's record selection runs in one compute pass
  // before the field pass that draws it.
  const replay:Replay[]=[],convert:{record:GPUBufferBinding;slot:Slot}[]=[];
  for(const {draw,sourceDomain,heights,junctions}of draws){
  const key=draw.recipe??draw.pipeline;if(!key)throw Error('Native field draw has no pipeline source');
  // A screen-space pass (a fullscreen triangle or quad: a non-indexed draw
  // of at most six vertices, one instance) is an effect over the image, not
  // a surface. Recorded as a surface it relabels every pixel's owner and
  // depth (the fog composite erased the room from its own field).
  const screen=draw.renderer.geometryAdapter==='screen-effect';
  if(screen&&!field.primary)continue;
  if(draw.command==='bundles')throw Error('Native field render bundles require their recorded draw sources');
  const source=draw.recipe??renderPipelineSource(draw.pipeline!);if(!source?.fragmentCode||!source.descriptor.fragment)throw Error('Native field pipeline has no resolved fragment source');
  // The engine's text quads (pipeline text-<samples>) are authored text, drawn as native labels (semantic-text.ts), not surfaces.
  if(/^text-\d+$/.test(source.descriptor.label??''))continue;
  // tone2: an additive draw (colour blend one/one) is an emissive effect, not a surface.
  const additive=source.descriptor.fragment.targets?.[0]?.blend?.color;const emissive=additive?.srcFactor==='one'&&additive?.dstFactor==='one';
  const recorded=this.compile(primary?this.primaryPipelines:this.pipelines,key,source,emissive,screen,primary,false);
  // Corner replay candidate (the contract above) and its legal views.
  const index=draw.index,indirect=draw.command==='draw-indexed-indirect';
  let corner:Replay['corner'];let boundIndex:GPUBufferBinding|undefined;let record:GPUBufferBinding|undefined;const words=new Uint32Array(64);
  if(!screen&&!emissive&&index&&(indirect||draw.command==='draw-indexed')&&draw.vertices.length===0&&(source.descriptor.primitive?.topology??'triangle-list')==='triangle-list'&&(index.buffer.usage&GPUBufferUsage.STORAGE)!==0){
   const bytes=index.format==='uint16'?2:4,start=index.offset??0;
   let view:{offset:number;size:number}|undefined;
   if(!indirect){
    const [count,instances,first,base,firstInstance]=draw.arguments as number[];
    view=this.indexView(index.buffer,start+(first??0)*bytes,start+((first??0)+count!)*bytes);
    if(view){words[24]=(start+(first??0)*bytes-view.offset)/bytes;words[25]=(base??0)>>>0;words.set([count!,instances??1,0,firstInstance??0],28);}
   }else{
    const buffer=draw.arguments[0] as GPUBuffer,at=Number(draw.arguments[1]);
    const recordAt=alignDown(at,this.device.limits.minStorageBufferOffsetAlignment),recordSize=at+20-recordAt;
    const end=Math.min(index.buffer.size,index.size!==undefined?start+index.size:index.buffer.size);
    const windowAt=alignDown(start,this.device.limits.minStorageBufferOffsetAlignment),windowSize=Math.floor(Math.min(end-windowAt,this.device.limits.maxStorageBufferBindingSize)/4)*4;
    if((buffer.usage&GPUBufferUsage.STORAGE)!==0&&at%4===0&&recordAt+recordSize<=buffer.size&&recordSize<=this.device.limits.maxStorageBufferBindingSize&&windowSize>=4){
     view={offset:windowAt,size:windowSize};record={buffer,offset:recordAt,size:recordSize};
     words[22]=(at-recordAt)/4;words[26]=(start-windowAt)/bytes;words[37]=Math.floor(windowSize/bytes);
    }
   }
   if(view){
    // Complete native bounds do not depend on a part graph finishing. The
    // original index window and native vertex ABI already establish the draw.
    // Face/corner identity keeps its stricter independent source-map contract.
    boundIndex={buffer:index.buffer,offset:view.offset,size:view.size};words[27]=bytes;
    if(faces&&sourceDomain!==undefined){
     const compiled=this.compile(primary?this.primaryCornerPipelines:this.cornerPipelines,key,source,emissive,screen,primary,true);
     if(compiled.stage.corners){
      corner={compiled,view:boundIndex,indirect,heights:heights?.buffer};
      if(heights){words[21]=heights.corners;words[23]=1;}
     }
    }
   }
  }
  const stage=recorded.stage;
  const domain=sourceDomain??this.domain(draw);
  (field.sources as Map<number,SurfaceField['sources'] extends ReadonlyMap<number,infer T>?T:never>).set(domain,{kind:stage.ownerKind,hasUV:stage.hasUV,stage:draw.stage});
  // Words 21..39 describe the exact native index window for bounds and/or
  // corner replay. Draws with neither capability keep these words zero.
  const slot=this.slot(draw);
  const boundCompute=boundIndex&&!screen?this.boundCompute(key,stage):undefined;
  if(!corner&&!boundCompute)words.fill(0);
  const floats=new Float32Array(words.buffer);floats.set(field.worldFromClip);floats.set([field.width,field.height,0,0],16);
  // Domain bit30 distinguishes raw producers; bits31/29 carry the actual
  // invocation's identity/UV contract. A shared mesh's last material cannot
  // relabel another material's fragments.
  // Producer identity comes from each actual vertex invocation. A standard
  // material can mix valid ECS eids with eid=0xffffffff producer rows.
  words[20]=(domain|(stage.hasUV?0x20000000:0))>>>0;
  const boundWords=boundView(field.width,field.height,draw.viewport??[0,0,field.width,field.height],words[20]!,junctions?.vertexBase??0);
  if(boundWords.some((w,i)=>w!==slot.boundWords[i])){this.device.queue.writeBuffer(slot.boundParams,0,boundWords);slot.boundWords=boundWords;}
  const converted=indirect&&!!(corner||boundCompute);
  if(slot.indirect!==converted||slot.words.length!==64||words.some((word,i)=>word!==slot.words[i])){this.device.queue.writeBuffer(slot.params,0,words);slot.words=words;slot.indirect=converted;}
  if(converted)convert.push({record:record!,slot});
  if(boundCompute&&!indirect){const count=words[28]!*words[29]!;if(count<=0xffffffc0){const groups=Math.ceil(count/64);words[40]=Math.min(groups,65535);words[41]=Math.ceil(groups/65535);words[42]=1;this.device.queue.writeBuffer(slot.params,160,words.subarray(40,43));}else{words[44]=words[28]!;words.set([words[29]!,0,words[25]!,words[31]!],45);this.device.queue.writeBuffer(slot.params,176,words.subarray(44,49));}}
  replay.push({draw,recorded,slot,bound:screen?undefined:this.bound(key,source,recorded.stage),boundCompute,boundIndex,junctions:junctions?.buffer,...(corner?{corner}:{})});
  }
  if(convert.length){
   this.cornerDraw??=this.device.createComputePipeline({label:'MAIN field corner replay records',layout:'auto',compute:{module:this.device.createShaderModule({label:'MAIN field corner replay records',code:CORNER_DRAW_SHADER}),entryPoint:'mainCornerDraw'}});
   const cpass=encoder.beginComputePass({label:'MAIN field corner replay records'});cpass.setPipeline(this.cornerDraw);
   for(const {record,slot}of convert){
    const held=slot.convert?.record;
    if(!held||held.buffer!==record.buffer||held.offset!==record.offset||held.size!==record.size)slot.convert={record,group:this.device.createBindGroup({layout:this.cornerDraw.getBindGroupLayout(0),entries:[{binding:0,resource:record},{binding:1,resource:{buffer:slot.params}}]})};
    cpass.setBindGroup(0,slot.convert!.group);cpass.dispatchWorkgroups(1);
   }
   cpass.end();
  }
  let pass:GPURenderPassEncoder|undefined;
  const bind=(target:GPURenderPassEncoder|GPUComputePassEncoder,draw:PhaseGeometryDraw,compiled:AnyCompiled,slot:Slot,corner?:Replay['corner'],junctions?:GPUBuffer,boundIndex?:GPUBufferBinding)=>{
   const stage=compiled.stage;
   if('compute'in compiled)(target as GPUComputePassEncoder).setPipeline(compiled.pipeline);else (target as GPURenderPassEncoder).setPipeline(compiled.pipeline);
   for(const native of draw.groups){
    if(native.index===stage.group)continue;
    const used=stage.resources.get(native.index);if(!used)continue;
    let cache=compiled.groups.get(native.index);if(!cache){cache=new WeakMap();compiled.groups.set(native.index,cache);}
    let group=native.offsets.length?undefined:cache.get(native.group);
    if(!group){
     const original=bindGroupSource(native.group);if(!original)throw Error('Native field source bind group is unavailable');
     const offsets=new Map<number,number>();
     if(native.offsets.length){
      if(!original.layout)throw Error('Native field dynamic offsets lack their original layout');
      const dynamic=Array.from(original.layout.entries).filter(e=>e.buffer?.hasDynamicOffset).sort((a,b)=>a.binding-b.binding);
      if(dynamic.length!==native.offsets.length)throw Error('Native field dynamic offset count changed');
      dynamic.forEach((entry,i)=>offsets.set(entry.binding,native.offsets[i]!));
     }
     const entries=Array.from(original.descriptor.entries).filter(entry=>used.has(entry.binding)).map(entry=>{
      const offset=offsets.get(entry.binding);if(offset===undefined)return entry;
      if(!('buffer'in entry.resource)||entry.resource.size===undefined)throw Error('Native field dynamic source needs an explicit range');
      return {...entry,resource:{...entry.resource,offset:(entry.resource.offset??0)+offset}};
     });
     group=this.device.createBindGroup({layout:compiled.pipeline.getBindGroupLayout(native.index),entries});if(!native.offsets.length)cache.set(native.group,group);
    }
    target.setBindGroup(native.index,group);
   }
   let own=slot.groups.get(compiled);const view='compute'in compiled?boundIndex:corner?.view;
   if(!own||own.coverage!==field.emissiveCoverage||own.bounds!==field.bounds||own.poses!==field.poses||own.junctions!==junctions||own.heights!==corner?.heights||own.view?.buffer!==view?.buffer||own.view?.offset!==view?.offset||own.view?.size!==view?.size){
    own={coverage:field.emissiveCoverage,bounds:field.bounds,poses:field.poses,junctions,view,heights:corner?.heights,group:this.device.createBindGroup({layout:compiled.pipeline.getBindGroupLayout(stage.group),entries:'compute'in compiled?[
     {binding:0,resource:{buffer:slot.boundParams}},{binding:1,resource:view!},{binding:2,resource:{buffer:slot.params}},
     {binding:4,resource:{buffer:field.bounds}},{binding:5,resource:{buffer:field.poses!}},{binding:6,resource:{buffer:junctions??(this.emptyHeights??=this.device.createBuffer({label:'MAIN no source junctions',size:16,usage:GPUBufferUsage.STORAGE}))}}
    ].filter(e=>stage.resources.get(stage.group)?.has(e.binding)):[...(stage.resources.get(stage.group)?.has(0)?[{binding:0,resource:{buffer:stage.resources.get(stage.group)?.has(4)?slot.boundParams:slot.params}}]:[]),...(stage.resources.get(stage.group)?.has(4)?[{binding:4,resource:{buffer:field.bounds!}}]:[]),...(stage.resources.get(stage.group)?.has(5)?[{binding:5,resource:{buffer:field.poses!}},{binding:6,resource:{buffer:junctions??(this.emptyHeights??=this.device.createBuffer({label:'MAIN no source junctions',size:16,usage:GPUBufferUsage.STORAGE}))}}]:[]),...(stage.resources.get(stage.group)?.has(1)?[{binding:1,resource:{buffer:field.emissiveCoverage!}}]:[]),
     ...(corner?[{binding:2,resource:corner.view},{binding:3,resource:{buffer:corner.heights??(this.emptyHeights??=this.device.createBuffer({label:'MAIN no source corner heights',size:16,usage:GPUBufferUsage.STORAGE}))}}]:[])]})};
    slot.groups.set(compiled,own);
   }
   target.setBindGroup(stage.group,own.group);
  };
  const compute=encoder.beginComputePass({label:'MAIN A3 all native compute vertices'});
  for(const {draw,slot,boundCompute,junctions,corner,boundIndex}of replay)if(boundCompute){bind(compute,draw,boundCompute,slot,corner,junctions,boundIndex);compute.dispatchWorkgroupsIndirect(slot.params,160);}
  compute.end();encoder.copyBufferToBuffer(resident.bounds,BOUND_ACCUM_BYTES,resident.poses,0,SOURCE_POSE_BYTES);
  const bounds=encoder.beginRenderPass({label:'MAIN A3 all native posed vertices',colorAttachments:[{view:this.boundTarget.createView(),loadOp:'clear',storeOp:'discard'}]});
  for(const {draw,slot,bound,boundCompute,junctions}of replay){if(!bound)continue;if(boundCompute){if(draw.command==='draw-indexed-indirect'){bind(bounds,draw,bound,slot,undefined,junctions);bounds.setIndexBuffer(draw.index!.buffer,draw.index!.format,draw.index!.offset,draw.index!.size);bounds.drawIndexedIndirect(slot.params,176);}else if((draw.arguments[0] as number)*(draw.arguments[1] as number??1)>0xffffffc0){bind(bounds,draw,bound,slot,undefined,junctions);bounds.setIndexBuffer(draw.index!.buffer,draw.index!.format,draw.index!.offset,draw.index!.size);bounds.drawIndexed(...draw.arguments as [number,number,number,number,number]);}continue;}bind(bounds,draw,bound,slot,undefined,junctions);for(const v of draw.vertices)bounds.setVertexBuffer(v.slot,v.buffer,v.offset,v.size);if(draw.index)bounds.setIndexBuffer(draw.index.buffer,draw.index.format,draw.index.offset,draw.index.size);
   const a=draw.arguments;if(draw.command==='draw')bounds.draw(...a as [number,number,number,number]);else if(draw.command==='draw-indexed')bounds.drawIndexed(...a as [number,number,number,number,number]);else if(draw.command==='draw-indirect')bounds.drawIndirect(...a as [GPUBuffer,number]);else if(draw.command==='draw-indexed-indirect')bounds.drawIndexedIndirect(...a as [GPUBuffer,number]);}
  bounds.end();encoder.copyBufferToBuffer(resident.poses,0,resident.bounds,BOUND_ACCUM_BYTES,SOURCE_POSE_BYTES);mergeNativeBounds(this.device,encoder,resident.bounds);
  try{for(const {draw,recorded,slot,corner}of replay){const params=slot.params;
  pass??=open();
  // A new pass used to supply these defaults implicitly. Reset them for
  // each draw so a clipped/viewport draw cannot leak state to its successor.
  const state=(target:GPURenderPassEncoder)=>{
   target.setViewport(...(draw.viewport??[0,0,field.width,field.height,0,1]) as [number,number,number,number,number,number]);
   target.setScissorRect(...(draw.scissor??[0,0,field.width,field.height]) as [number,number,number,number]);
   if(draw.blendConstant)target.setBlendConstant(draw.blendConstant);
   if(draw.stencilReference!==undefined)target.setStencilReference(draw.stencilReference);
  };
  const args=draw.arguments;
  if(corner){
   // Corner replay: the same triangles, non-indexed (direct: from the CPU
   // words; indirect: words 28..31, non-empty only when proven in window).
   bind(pass,draw,corner.compiled,slot,corner);state(pass);
   if(!corner.indirect){const [count,instances,,,firstInstance]=args as number[];pass.draw(count!,instances??1,0,firstInstance??0);continue;}
   pass.drawIndirect(params,112);
   // The recorded draw, exactly as recorded, non-empty only when the corner
   // draw is empty (words 32..36: the record's own words).
   bind(pass,draw,recorded,slot);
   for(const v of draw.vertices)pass.setVertexBuffer(v.slot,v.buffer,v.offset,v.size);
   pass.setIndexBuffer(draw.index!.buffer,draw.index!.format,draw.index!.offset,draw.index!.size);
   state(pass);pass.drawIndexedIndirect(params,128);continue;
  }
  bind(pass,draw,recorded,slot);
  for(const v of draw.vertices)pass.setVertexBuffer(v.slot,v.buffer,v.offset,v.size);
  if(draw.index)pass.setIndexBuffer(draw.index.buffer,draw.index.format,draw.index.offset,draw.index.size);
  state(pass);
  if(draw.command==='draw')pass.draw(...args as [number,number,number,number]);
  else if(draw.command==='draw-indexed')pass.drawIndexed(...args as [number,number,number,number,number]);
  else if(draw.command==='draw-indirect')pass.drawIndirect(...args as [GPUBuffer,number]);
  else if(draw.command==='draw-indexed-indirect')pass.drawIndexedIndirect(...args as [GPUBuffer,number]);
  }}finally{pass?.end();}
 }
 /** Keep a pending GPU native job's SAME-pose masks alive. A camera may
  * change target/resolution while another target still awaits compact tone;
  * neither a clear nor a resize may overwrite that job's visibility field. */
 retain(field:SurfaceField):()=>void{
  const resident=this.retained.get(field.textures);if(!resident)throw Error('Cannot retain a foreign native field');
  resident.users++;let released=false;
  return ()=>{if(released)return;released=true;resident.users--;};
 }
 private destroy(resident:Resident):void{resident.textures.forEach(t=>t.destroy());resident.faces.destroy();resident.depth.destroy();resident.coverage?.destroy();resident.bounds.destroy();resident.poses.destroy();this.retained.delete(resident.textures);}
 submitted():void{
  // A draw not replayed for 512 submits gives its slots back.
  if(++this.epoch%512===0)for(const [key,held]of this.slots)if(this.epoch-held.epoch>512){for(const slot of held.list){slot.params.destroy();slot.boundParams.destroy();}this.slots.delete(key);}
  // Reuse only released SAME-pose fields; status readback has finished all
  // GPU consumers by then. Two free spares bound this overlap allocation.
  let spares=0;
  this.retired=this.retired.filter(resident=>{if(resident.users)return true;if(this.resident&&resident.width===this.resident.width&&resident.height===this.resident.height&&resident.primary===this.resident.primary&&spares++<2)return true;this.destroy(resident);return false;});
 }
 dispose():void{
  this.submitted();for(const resident of this.retired)this.destroy(resident);this.retired=[];
  if(this.resident)this.destroy(this.resident);this.resident=undefined;
  this.boundTarget.destroy();
  this.emptyHeights?.destroy();this.emptyHeights=undefined;for(const held of this.slots.values())for(const slot of held.list){slot.params.destroy();slot.boundParams.destroy();}this.slots.clear();
 }
}

/**
 * Drop field owners for views which have left the world.  The plugin owns the
 * map, so a removed camera otherwise keeps its five field textures and depth
 * texture until the whole World is disposed.  `pending` is supplied by the
 * caller from the target queue: while any text job is pending, retain every
 * map entry so a SAME-pose job can release its field and its submission can
 * still reach `submitted()` safely.  The next non-pending frame performs the
 * actual owner destruction.
 */
export function pruneInactiveSurfaceFields(
 fields:Map<number,SurfaceFields>,
 active:ReadonlySet<number>,
 pending:boolean,
):void{
 if(pending)return;
 for(const [eid,owner] of fields){
  if(active.has(eid))continue;
  fields.delete(eid);
  owner.dispose();
 }
}
