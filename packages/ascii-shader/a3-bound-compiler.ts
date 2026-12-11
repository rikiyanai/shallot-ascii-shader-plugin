import {WgslReflect} from 'wgsl_reflect';
import type {FieldStage,NativeVertexProgram} from './field-stage.ts';
import {sourcePoseWriter} from './b1-source-pose.ts';

/** A3: complete native posed vertices, BEFORE visibility, keyed by exact source/owner.
 * Replaying points into a small carrier executes every vertex without clipping it to the camera.
 * The fragment folds its original clip position, not the texel or the visible silhouette.
 * The host replays the original index/instance ranges, buffers and vertex function. */
export const BOUND_SLOTS=65521,BOUND_WORDS=1+BOUND_SLOTS*8,BOUND_BYTES=4*BOUND_WORDS;
/** A parallel partial table plus the canonical output. Full partial tables
 * fall back to the canonical fold; capacity and completeness never shrink. */
export const BOUND_ACCUM_BYTES=2*BOUND_BYTES;
/** Carrier pixels are scheduling lanes, never the measured coordinates.
 * One pixel serialized all native vertices at the raster/fragment stage. */
export const BOUND_CARRIER_SIZE=64;
/** Record flags: positive-eye vertices, non-positive-eye vertices, arithmetic overflow.
 * 1 = finite projection, 2 = empty behind-eye source, 3 = cross-eye/unbounded; bit4 = overflow.
 * Depth clipping is visibility, not a reason to invalidate a finite x/y projection. */
/** A3 view input: native draw viewport, field extent, exact owner domain. */
export function boundView(width:number,height:number,viewport:readonly number[],domain:number,vertexBase=0):Uint32Array{
 const words=new Uint32Array(8);new Float32Array(words.buffer).set([viewport[0]!,viewport[1]!,viewport[2]!,viewport[3]!,width,height]);words[6]=domain;words[7]=vertexBase;return words;
}
const FOLD=/* wgsl */`
fn ordered(v:f32)->u32{let u=bitcast<u32>(v);return select(u|0x80000000u,~u,(u&0x80000000u)!=0u);}
fn claim(at:u32,key:u32)->bool{var old=atomicLoad(&mainBounds[at]);loop{if(old!=0u){return old==key;}let r=atomicCompareExchangeWeak(&mainBounds[at],0u,key);if(r.exchanged){return true;}old=r.old_value;}return false;}
fn foldTable(owner:vec2u,c:vec4f,base:u32,hash:u32,probes:u32)->bool{
 let key=owner+vec2u(1u);
 for(var i=0u;i<probes;i++){
  let a=base+1u+((hash+i)%${BOUND_SLOTS}u)*8u;
  if(!claim(a,key.x)||!claim(a+1u,key.y)){continue;}
  if(!all(abs(vec3f(c.xy,c.w))<=vec3f(3.4028234e38))){atomicOr(&mainBounds[a+6u],4u);return true;}
  if(c.w<=0.0){atomicOr(&mainBounds[a+6u],2u);return true;}
  let q=c.xy/c.w;
  if(!all(abs(q)<=vec2f(3.4028234e38))){atomicOr(&mainBounds[a+6u],4u);return true;}
  for(var k=0u;k<2u;k++){let v=ordered(q[k]);if(atomicLoad(&mainBounds[a+2u+k])<~v){atomicMax(&mainBounds[a+2u+k],~v);}if(atomicLoad(&mainBounds[a+4u+k])<v){atomicMax(&mainBounds[a+4u+k],v);}}
  if((atomicLoad(&mainBounds[a+6u])&1u)==0u){atomicOr(&mainBounds[a+6u],1u);}return true;
 }
 return false;
}
fn foldPacked(owner:vec2u,lower:vec2u,upper:vec2u,flags:u32,lane:u32){
 let key=owner+vec2u(1u);let hash=owner.x*0x9e3779b1u+owner.y*0x85ebca77u;
 for(var table=0u;table<2u;table++){let base=select(${BOUND_WORDS}u,0u,table==1u);let start=hash+select((lane&63u)*0x27d4eb2fu,0u,table==1u);let probes=select(64u,${BOUND_SLOTS}u,table==1u);
  for(var i=0u;i<probes;i++){let at=base+1u+((start+i)%${BOUND_SLOTS}u)*8u;if(!claim(at,key.x)||!claim(at+1u,key.y)){continue;}
   let extrema=vec4u(lower,upper);for(var k=0u;k<4u;k++){if(atomicLoad(&mainBounds[at+2u+k])<extrema[k]){atomicMax(&mainBounds[at+2u+k],extrema[k]);}}if((atomicLoad(&mainBounds[at+6u])&flags)!=flags){atomicOr(&mainBounds[at+6u],flags);}return;
  }
 }atomicStore(&mainBounds[0],1u);
}
fn fold(owner:vec2u,c:vec4f){
 let bits=bitcast<vec4u>(c);var spread=bits.x*0x9e3779b1u+bits.y*0x85ebca77u+bits.z*0xc2b2ae3du+bits.w;spread^=spread>>16u;spread*=0x7feb352du;spread^=spread>>15u;spread*=0x846ca68bu;spread^=spread>>16u;let lane=spread&63u;
 let hash=owner.x*0x9e3779b1u+owner.y*0x85ebca77u;
 if(foldTable(owner,c,${BOUND_WORDS}u,hash+lane*0x27d4eb2fu,64u)){return;}
 if(!foldTable(owner,c,0u,hash,${BOUND_SLOTS}u)){atomicStore(&mainBounds[0],1u);}
}`;
const CARRIER=/* wgsl */`
fn boundCarrier(clip:vec4f)->vec4f{
 let bits=bitcast<vec4u>(clip);
 var hash=bits.x*0x9e3779b1u+bits.y*0x85ebca77u+bits.z*0xc2b2ae3du+bits.w;
 hash^=hash>>16u;hash*=0x7feb352du;hash^=hash>>15u;hash*=0x846ca68bu;hash^=hash>>16u;
 let cell=vec2u(hash&63u,(hash>>6u)&63u);
 return vec4f((vec2f(cell)+vec2f(.5))/64.0*2.0-vec2f(1.0),.5,1.0);
}
`;
/** Consume A1's callable native-pose programme unchanged. No entry-point text rewriting. */
export function boundStage(program:NativeVertexProgram):FieldStage{
 const used=new Set([...program.arguments,program.instance.split('.')[0]!]),fresh=(base:string)=>{let name=base;while(used.has(name))name+='X';used.add(name);return name;};
 const native=fresh('mainBoundPose'),clip=fresh('mainBoundClip'),scale=fresh('mainBoundScale'),shift=fresh('mainBoundShift');
 const {group}=program,eid=program.entity?`${native}.${program.entity}`:undefined,row=program.row?`${native}.${program.row}`:program.instance;
 const producer=eid?`${eid}==0xffffffffu`:'true',owner=eid?`select(${eid},${row},${producer})`:row;
 const parameters=`struct MainBoundParameters {viewport:vec4f,extent:vec2f,domain:u32,vertexBase:u32}
@group(${group}) @binding(0) var<uniform> mainBound:MainBoundParameters;
`;
 const vertex=program.code+CARRIER+parameters+`
struct MainBoundVertex {@builtin(position) position:vec4f,@location(0) @interpolate(flat) clip:vec4f,@location(1) @interpolate(flat) owner:vec2u${program.vertex?',@location(2) @interpolate(flat) sourceVertex:u32':''}}
@vertex fn mainBoundVertex(${program.declarations.join(',')})->MainBoundVertex{
 let ${native}=${program.entry}(${program.arguments.join(',')});
 let ${clip}=${program.position?`${native}.${program.position}`:native};let ${scale}=mainBound.viewport.zw/mainBound.extent;let ${shift}=mainBound.viewport.xy/mainBound.extent*vec2f(2,-2)+vec2f(-1,1)+${scale}*vec2f(1,-1);
 return MainBoundVertex(boundCarrier(${clip}),vec4f(${clip}.xy*${scale}+${shift}*${clip}.w,${clip}.zw),${program.ownerField?`${native}.${program.ownerField}`:`vec2u(mainBound.domain|select(0u,0x80000000u,${producer}),${owner})`}${program.vertex?','+program.vertex:''});
}`;
 const fragment=(program.vertex?parameters+sourcePoseWriter(group):'')+`@group(${group}) @binding(4) var<storage,read_write> mainBounds:array<atomic<u32>>;
${FOLD}
@fragment fn mainBoundFragment(@location(0) @interpolate(flat) clip:vec4f,@location(1) @interpolate(flat) owner:vec2u${program.vertex?',@location(2) @interpolate(flat) sourceVertex:u32':''}){fold(owner,clip);${program.vertex?'sourcePose(owner,sourceVertex,clip);':''}}`;
 const resources=new Map<number,Set<number>>();
 for(const e of [new WgslReflect(vertex).entry.vertex.find(e=>e.name==='mainBoundVertex')!,new WgslReflect(fragment).entry.fragment[0]!])for(const r of e.resources){const s=resources.get(r.group)??new Set<number>();s.add(r.binding);resources.set(r.group,s);}
 return {vertex,fragment,group,resources,ownerKind:'mixed',hasUV:false,faces:false,corners:false};
}
/** Both host adapters use the same A3 pipeline and binding schema. */
export function compileBoundPipeline(device:GPUDevice,program:NativeVertexProgram,buffers?:Iterable<GPUVertexBufferLayout|null>,prefix?:readonly GPUBindGroupLayout[]):{stage:FieldStage;pipeline:GPURenderPipeline}{
 const stage=boundStage(program),own=device.createBindGroupLayout({entries:[...(stage.resources.get(stage.group)?.has(0)?[{binding:0,visibility:GPUShaderStage.VERTEX|(program.vertex?GPUShaderStage.FRAGMENT:0),buffer:{type:'uniform' as const}}]:[]),{binding:4,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'storage' as const}},...(program.vertex?[{binding:5,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'storage' as const}},{binding:6,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'read-only-storage' as const}}]:[])]});
 const layout=prefix?device.createPipelineLayout({bindGroupLayouts:[...prefix,own]}):'auto';
 return {stage,pipeline:device.createRenderPipeline({label:'MAIN A3 complete native pose',layout,vertex:{module:device.createShaderModule({code:stage.vertex}),entryPoint:'mainBoundVertex',buffers:buffers?Array.from(buffers):undefined},fragment:{module:device.createShaderModule({code:stage.fragment}),entryPoint:'mainBoundFragment',targets:[{format:'r8unorm',writeMask:0}]},primitive:{topology:'point-list'}})};
}

const MERGE=/* wgsl */`
@group(0) @binding(0) var<storage,read_write> mainBounds:array<atomic<u32>>;
fn claim(at:u32,key:u32)->bool{var old=atomicLoad(&mainBounds[at]);loop{if(old!=0u){return old==key;}let r=atomicCompareExchangeWeak(&mainBounds[at],0u,key);if(r.exchanged){return true;}old=r.old_value;}return false;}
@compute @workgroup_size(64) fn merge(@builtin(global_invocation_id) id:vec3u){
 if(id.x>=${BOUND_SLOTS}u){return;}let source=${BOUND_WORDS+1}u+id.x*8u;
 let x=atomicLoad(&mainBounds[source]);let y=atomicLoad(&mainBounds[source+1u]);let flags=atomicLoad(&mainBounds[source+6u]);
 if(x==0u||y==0u||flags==0u){return;}let hash=(x-1u)*0x9e3779b1u+(y-1u)*0x85ebca77u;
 for(var i=0u;i<${BOUND_SLOTS}u;i++){let a=1u+((hash+i)%${BOUND_SLOTS}u)*8u;if(!claim(a,x)||!claim(a+1u,y)){continue;}
  for(var k=2u;k<6u;k++){atomicMax(&mainBounds[a+k],atomicLoad(&mainBounds[source+k]));}atomicOr(&mainBounds[a+6u],flags);return;
 }atomicStore(&mainBounds[0],1u);
}`;
const reductions=new WeakMap<GPUDevice,GPUComputePipeline>();
/** Merge exact ordered extrema/flags once, after every native vertex ran.
 * B4 and every existing consumer still read the canonical first BOUND_BYTES. */
export function mergeNativeBounds(device:GPUDevice,encoder:GPUCommandEncoder,bounds:GPUBuffer):void{
 let pipeline=reductions.get(device);if(!pipeline){pipeline=device.createComputePipeline({label:'MAIN A3 exact partial-bound merge',layout:'auto',compute:{module:device.createShaderModule({code:MERGE}),entryPoint:'merge'}});reductions.set(device,pipeline);}
 const pass=encoder.beginComputePass({label:'MAIN A3 exact partial-bound merge'});pass.setPipeline(pipeline);pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:bounds}}]}));pass.dispatchWorkgroups(Math.ceil(BOUND_SLOTS/64));pass.end();
}

export interface NativeBoundCompute {readonly compute:true;readonly stage:{readonly group:number;readonly resources:ReadonlyMap<number,ReadonlySet<number>>};readonly pipeline:GPUComputePipeline}
/** Capability-based replay of the SAME callable native vertex function. Original
 * index/instance windows select every invocation; other ABIs keep raster replay. */
export function compileNativeBoundCompute(device:GPUDevice,program:NativeVertexProgram):NativeBoundCompute|undefined{
 if(!program.vertex)return;
 // These scratch locals cannot shadow a native input. Unsupported input
 // names keep complete raster replay rather than selecting an invalid ABI.
 const scratch=new Set(['groupId','local','n','count','instances','total','groups','groupIndex','element','index','nativeVertexIndex','nativeInstanceIndex','mainComputeNativePose','clip','scale','shift','projected','owner','flags','encoded','q','x','y','first','extrema','i']);
 if(program.declarations.some(d=>scratch.has(/(\w+)\s*:/.exec(d)?.[1]??'')))return;
 const reflection=new WgslReflect(program.code),inputs:string[]=[];
 for(const declaration of program.declarations){
  const builtin=/^\s*@builtin\((vertex_index|instance_index)\)\s+(\w+)\s*:\s*u32\s*$/.exec(declaration);
  if(builtin){inputs.push(`let ${builtin[2]}=${builtin[1]==='vertex_index'?'nativeVertexIndex':'nativeInstanceIndex'};`);continue;}
  const argument=/^\s*(\w+)\s*:\s*(\w+)\s*$/.exec(declaration);if(!argument)return;
  const type=reflection.structs.find(s=>s.name===argument[2]);if(!type)return;
  inputs.push(`var ${argument[1]}:${argument[2]};`);
  for(const member of type.members){const builtin=member.attributes?.find(a=>a.name==='builtin')?.value;
   if((builtin!=='vertex_index'&&builtin!=='instance_index')||member.type.getTypeName()!=='u32')return;
   inputs.push(`${argument[1]}.${member.name}=${builtin==='vertex_index'?'nativeVertexIndex':'nativeInstanceIndex'};`);
  }
 }
 const instance=program.instance;
 const group=program.group,native='mainComputeNativePose',clip=program.position?`${native}.${program.position}`:native;
 const producer=program.entity?`${native}.${program.entity}==0xffffffffu`:'true',owner=program.entity?`select(${native}.${program.entity},${program.row?`${native}.${program.row}`:instance},${producer})`:(program.row?`${native}.${program.row}`:instance);
 const code=program.code+`
 struct MainBoundParameters {viewport:vec4f,extent:vec2f,domain:u32,vertexBase:u32}
 @group(${group}) @binding(0) var<uniform> mainBound:MainBoundParameters;
 @group(${group}) @binding(1) var<storage,read> boundIndices:array<u32>;
 struct NativeBoundDraw {words:array<vec4u,16>}
 @group(${group}) @binding(2) var<uniform> boundDraw:NativeBoundDraw;
 fn boundWord(i:u32)->u32{return boundDraw.words[i/4u][i%4u];}
 @group(${group}) @binding(4) var<storage,read_write> mainBounds:array<atomic<u32>>;
 ${sourcePoseWriter(group,{name:'mainBounds',offset:BOUND_ACCUM_BYTES/4})}
 ${FOLD}
 var<workgroup> boundOwners:array<vec2u,64>;
 var<workgroup> boundExtrema:array<vec4u,64>;
 var<workgroup> boundFlags:array<u32,64>;
 @compute @workgroup_size(64) fn nativeBoundCompute(@builtin(workgroup_id) groupId:vec3u,@builtin(local_invocation_index) local:u32){
  let count=boundWord(28u);let instances=boundWord(29u);if(count==0u||instances==0u){return;}let total=count*instances;let groups=total/64u+select(0u,1u,total%64u!=0u);let groupIndex=groupId.x+groupId.y*65535u;if(groupIndex>=groups){return;}let n=groupIndex*64u+local;boundFlags[local]=0u;
  if(n<total){
  let element=boundWord(24u)+n%count;var index:u32;
  if(boundWord(27u)==2u){index=(boundIndices[element/2u]>>((element%2u)*16u))&65535u;}else{index=boundIndices[element];}
  let nativeVertexIndex=bitcast<u32>(i32(index)+bitcast<i32>(boundWord(25u)));let nativeInstanceIndex=boundWord(31u)+n/count;
  ${inputs.join("\n")}
  let ${native}=${program.entry}(${program.arguments.join(',')});let clip=${clip};
  let scale=mainBound.viewport.zw/mainBound.extent;let shift=mainBound.viewport.xy/mainBound.extent*vec2f(2,-2)+vec2f(-1,1)+scale*vec2f(1,-1);
  let projected=vec4f(clip.xy*scale+shift*clip.w,clip.zw);let owner=${program.ownerField?`${native}.${program.ownerField}`:`vec2u(mainBound.domain|select(0u,0x80000000u,${producer}),${owner})`};
  var flags=1u;var encoded=vec4u(0u);
  if(!all(abs(vec3f(projected.xy,projected.w))<=vec3f(3.4028234e38))){flags=4u;}else if(projected.w<=0.0){flags=2u;}
  else{let q=projected.xy/projected.w;if(!all(abs(q)<=vec2f(3.4028234e38))){flags=4u;}else{let x=ordered(q.x);let y=ordered(q.y);encoded=vec4u(~x,~y,x,y);}}
  boundOwners[local]=owner;boundExtrema[local]=encoded;boundFlags[local]=flags;sourcePose(owner,${program.vertex},projected);
  }
  workgroupBarrier();
  if(local==0u){for(var first=0u;first<64u;first++){
   if(boundFlags[first]==0u){continue;}let owner=boundOwners[first];var extrema=vec4u(0u);var flags=0u;
   for(var i=first;i<64u;i++){if(boundFlags[i]!=0u&&all(boundOwners[i]==owner)){extrema=max(extrema,boundExtrema[i]);flags|=boundFlags[i];boundFlags[i]=0u;}}
   foldPacked(owner,extrema.xy,extrema.zw,flags,groupIndex^first);
  }}
 }`;
 const entry=new WgslReflect(code).entry.compute.find(e=>e.name==='nativeBoundCompute')!;
 const storage=entry.resources.filter(r=>r.resourceType===1).length,uniforms=entry.resources.filter(r=>r.resourceType===0||(r.resourceType===3&&r.type.getTypeName()==='texture_external')).length;
 if(storage>device.limits.maxStorageBuffersPerShaderStage||uniforms>device.limits.maxUniformBuffersPerShaderStage)return;
 const resources=new Map<number,Set<number>>();for(const r of entry.resources){const used=resources.get(r.group)??new Set<number>();used.add(r.binding);resources.set(r.group,used);}
 return {compute:true,stage:{group,resources},pipeline:device.createComputePipeline({label:'MAIN A3 complete native compute pose',layout:'auto',compute:{module:device.createShaderModule({label:'MAIN A3 complete native compute pose',code}),entryPoint:'nativeBoundCompute'}})};
}
