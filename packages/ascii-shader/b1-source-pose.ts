/** B1's source-junction positions, written by the actual native vertex replay.
 * Keys retain source/instance/junction identity; positions are original clip
 * coordinates, never a nearby visible pixel or a rest/ECS pose substitute. */
export const SOURCE_POSE_SLOTS=131072,SOURCE_POSE_WORDS=1+SOURCE_POSE_SLOTS*8,SOURCE_POSE_BYTES=SOURCE_POSE_WORDS*4;
export function sourcePoseWriter(group:number,storage?:{name:string;offset:number}):string{const code=/* wgsl */`
@group(${group}) @binding(5) var<storage,read_write> mainPoses:array<atomic<u32>>;
@group(${group}) @binding(6) var<storage,read> mainJunctions:array<u32>;
fn poseClaim(at:u32,key:u32)->bool{var old=atomicLoad(&mainPoses[at]);loop{if(old!=0u){return old==key;}let r=atomicCompareExchangeWeak(&mainPoses[at],0u,key);if(r.exchanged){return true;}old=r.old_value;}}
fn sourcePose(owner:vec2u,vertex:u32,clip:vec4f){
 // Overflow already makes this whole optional pose table unusable to B4.
 // Keep complete bound folding, but do not hammer saturated pose slots.
 if(atomicLoad(&mainPoses[0])!=0u){return;}
 if(vertex<mainBound.vertexBase){return;}let v=vertex-mainBound.vertexBase;
 if(v>=arrayLength(&mainJunctions)){return;}let j=mainJunctions[v];if(j==0u){return;}
 let key=owner+vec2u(1u);let hash=owner.x*0x9e3779b1u+owner.y*0x85ebca77u+j*0xc2b2ae3du;
 for(var probe=0u;probe<64u;probe++){
  let at=1u+((hash+probe)%${SOURCE_POSE_SLOTS}u)*8u;
  if(!poseClaim(at,key.x)||!poseClaim(at+1u,key.y)||!poseClaim(at+2u,j)){continue;}
  // Repeated indexed invocations have the same native support position.
  // Exactly one writes its four coordinates; duplicates do not serialize
  // seven atomic writes to the same record on every incident triangle.
  if(atomicLoad(&mainPoses[at+3u])!=0u){return;}
  loop{let r=atomicCompareExchangeWeak(&mainPoses[at+3u],0u,1u);
   if(r.exchanged){for(var k=0u;k<4u;k++){atomicStore(&mainPoses[at+4u+k],bitcast<u32>(clip[k]));}atomicStore(&mainPoses[at+3u],2u);return;}
   if(r.old_value!=0u){return;}
  }
 }
 atomicStore(&mainPoses[0],1u);
}
`;return storage?code.replace(/@group\([^\n]+var<storage,read_write> mainPoses:array<atomic<u32>>;\n/,'').replaceAll('mainPoses[',`${storage.name}[${storage.offset}u+`):code;}

/** Consume only already-known B2 owners: hidden native vertices do not create
 * new page forms. The incumbent visible-corner producer remains the fallback
 * on overflow, a cut, a missing source map or the existing packed-page limit. */
export function sourcePoseReader(at:number,heldKeys:number,formsCount:number):string{return /* wgsl */`
fn posedForm(owner:vec2u)->u32{
 let key=owner+vec2u(1u);var slot=(owner.x*0x9e3779b1u+owner.y*0x85ebca77u)%${formsCount-1}u;
 for(var i=0u;i<64u;i++){
  let k=${heldKeys}u+(slot+1u)*2u;
  if(atomicLoad(&b2Held[k])==key.x&&atomicLoad(&b2Held[k+1u])==key.y){return slot+1u;}
  slot=(slot+1u)%${formsCount-1}u;
 }
 return 0u;
}
/** Native homogeneous clip positions, keyed by exact source, instance and original support. */
fn sourceClip(owner:vec2u,j:u32)->vec4f{
 let key=owner+vec2u(1u);let hash=owner.x*0x9e3779b1u+owner.y*0x85ebca77u+j*0xc2b2ae3du;
 for(var probe=0u;probe<64u;probe++){
  let s=${at}u+1u+((hash+probe)%${SOURCE_POSE_SLOTS}u)*8u;
  // The completed native pose pass only inserts, never deletes. An empty
  // first key terminates this exact linear-probe chain, including legacy
  // draws with no native supports; missing keys need not read all64 slots.
  let source=atomicLoad(&forms[s]);if(source==0u){return vec4f(0.0);}
  if(source==key.x&&atomicLoad(&forms[s+1u])==key.y&&atomicLoad(&forms[s+2u])==j){return vec4f(bitcast<f32>(atomicLoad(&forms[s+4u])),bitcast<f32>(atomicLoad(&forms[s+5u])),bitcast<f32>(atomicLoad(&forms[s+6u])),bitcast<f32>(atomicLoad(&forms[s+7u])));}
 }
 return vec4f(0.0);
}
@compute @workgroup_size(64) fn nativePosed(@builtin(global_invocation_id) id:vec3u){
 let base=${at}u;if(id.x>=${SOURCE_POSE_SLOTS}u||atomicLoad(&forms[base])!=0u){return;}
 let s=base+1u+id.x*8u;let j=atomicLoad(&forms[s+2u]);if(j==0u){return;}
 let owner=vec2u(atomicLoad(&forms[s]),atomicLoad(&forms[s+1u]))-vec2u(1u);
 let c=vec4f(bitcast<f32>(atomicLoad(&forms[s+4u])),bitcast<f32>(atomicLoad(&forms[s+5u])),bitcast<f32>(atomicLoad(&forms[s+6u])),bitcast<f32>(atomicLoad(&forms[s+7u])));
 if(c.w<=0.0||!all(abs(c)<=vec4f(3.4028234e38))){return;}
 let q=p.rect.xy+(c.xy/c.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;
 if(!all(abs(q)<=vec2f(3.4028234e38))||any(q<vec2f(0))||any(q>=vec2f(p.page.xy))){return;}
 let form=posedForm(owner);if(form==0u){return;}let slot=netSlot(form,j-1u,true);
 if(slot!=0u){
  // Native projected coordinates are finite and inside the page, hence y's
  // sign bit is free to distinguish this exact two-float record from the
  // incumbent packed visible-corner fallback. No 2048-pixel cut or rounding.
  atomicStore(&forms[slot+1u],bitcast<u32>(q.x));atomicStore(&forms[slot+5u],bitcast<u32>(q.y)|0x80000000u);
 }
}
`;}
