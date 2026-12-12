import type {NativeGlyph} from './native-page.ts';
import {isolateComputeEntry} from './gpu-compute-program.ts';
import type {SurfaceField} from './surface-fields.ts';
import {residentVocabulary,LADDER_WIDTHS,LADDER_GLYPHS,STEEP,SIZES,DIRS,PHASES,RECORD,WORD,GLYPHS,GAP_WIDTH,CURVE_MAX_ROWS,CURVE_LEVELS,CURVE_STRIDE,ARCH_WIDTH_MIN,ARCH_WIDTH_MAX,ARCH_WIDTHS,ARCH_HEIGHT_MAX,ARCH_RECORD,ARCH_PROFILES,HOOK_AT,HOOK_WIDTH_MIN,HOOK_WIDTH_MAX,HOOK_HEIGHT_MIN,HOOK_HEIGHT_MAX,HOOK_HEIGHTS,HOOK_PROFILES,FLAT_RECORD} from './a5-vocabulary.ts';
import {D10_LINE_CLASSES} from './d10-line-classes.ts';
import {SOURCE_VISIBILITY} from './source-visibility.ts';
import {b2Wgsl,bandEdges,B2_HELD_BYTES,B2_FORMS} from './b2-cull-lod.ts';
import {PART_DOMAIN,type PartSources} from './mesh-part-graph.ts';
import {b6Wgsl,B6_BYTES,B6_KINDS} from './b6-correspondence.ts';
import {BOUND_BYTES,BOUND_SLOTS} from './a3-bound-compiler.ts';
import {SOURCE_POSE_BYTES,SOURCE_POSE_SLOTS,sourcePoseReader} from './b1-source-pose.ts';
import {GPU_NATIVE_WORD_STRIDE,GPU_NATIVE_WORD_BYTES,issueGpuNativeTapeSeal,type GpuNativeTape} from './gpu-native-tape.ts';

/** G4 B3 + B2 + B4 (agreed non-search design, GOAL-EXECUTOR.md Roadmap), every frame on the GPU:
 * B3 classes: each page pixel's D10 classes (shared d10-line-classes.ts) and its form (B2 owner key).
 * Lines (orient): B2's band per form and class admits a pixel's classes (s: silhouettes and contours;
 *   m: + contacts and creases); the admitted line pixels around it (13 x 13
 *   second moments) say whether the line there is steep (30 degrees or more from the row) or shallow.
 * Anchors first (anchors): a chain's free end from the A2 part words takes its cap glyph before any path is traced.
 * Path playback (trace; one connected outline hugging the silhouette, judged by
 *   eye). A steep line is ONE feature path: the pixel at its top walks it down the page, splits it into
 *   runs (each within 2.5 px of its chord), reads ONE A5 grammar record per run (role, B2 band, the run's
 *   direction) and plays its word down the run's rows at the line's own place in each; a row the
 *   path only starts or ends in takes a tick. A shallow
 *   line is followed along its whole path, across rows, and plays as runs (each point within 3 px of its chord): ONE A5
 *   ladder per sloped run, ONE grammar record (role, band, row phase) per flat run, its unit repeated.
 * A round form 2-30 rows tall is ONE whole A6 round template (roundForms). Plane regions: A2's feature network (junctions and the
 *   shared edges between them), posed from the field's corner weights (posed), each path ONE run between its junctions' row lines (network). A4: small forms that meet are one group (their inner lines draw by rank);
 *   a path doubled by a parallel line inside one glyph is not drawn. A form has ONE ink.
 * Conflicts: in each row the higher rank keeps the pixels and the lower word is clipped at whole
 *   glyphs; nothing is moved, respelled or searched. */
export interface ArticulationResult {
 readonly resident?:{readonly tape:GpuNativeTape;readonly underdrawing?:GPUTexture;readonly glyphCount:number;read():Promise<{groups:readonly any[]}>;release():void};
 readonly unresolved:readonly string[];readonly sourceLines?:number;readonly unresolvedWords?:number;
}
const STEPS=['roll','classifyPixels','authoredConstruct','sourceConstruct','authoredTone','sourceTone','orient','roundForms','posed','placeCorners','nativePosed','netRows','netPlace','anchors','network','traceDispatch','trace','drawUnderdrawing','sortRows','nativeLayout','coverSelectedFeatures','publish','seal'] as const,NET=131072,ROW=17,CHAIN=128,ROWCAP=512,PATH=512,RUNS=48,FEATURE_LANES=32,TRACE_LANES=64,NONE='0xffffffffu',FORM_WORDS=65521*8;
const NET_WORDS=6;
const BOUNDS_AT=FORM_WORDS+NET*NET_WORDS;
const POSES_AT=BOUNDS_AT+BOUND_BYTES/4;
const FEATURE_QUEUE_AT=POSES_AT+SOURCE_POSE_BYTES/4,FEATURE_PIXELS_AT=FEATURE_QUEUE_AT+3+B2_FORMS;
/** B4 consumes A3's finite/empty/cross-eye/overflow states, not a fabricated finite extent.
 * Cross-eye sources have unbounded projected size and a viewport envelope for their visible
 * parent; never fit a whole round template to that envelope. Capacity overflow remains a failure. */
export function boundReader(at:number):string{return /* wgsl */`
struct SourceBound {extent:vec4f,state:u32} // 0 missing, 1 finite, 2 empty, 3 cross-eye, 4 overflow
fn unorder(v:u32)->f32{return bitcast<f32>(select(~v,v&0x7fffffffu,(v&0x80000000u)!=0u));}
fn sourceBound(form:u32)->SourceBound{
 let base=${at}u;let envelope=vec4f(p.rect.xy,p.rect.xy+p.rect.zw);
 let a=${65521*4}u+form*2u;let key=vec2u(atomicLoad(&b2Held[a]),atomicLoad(&b2Held[a+1u]));let o=key-vec2u(1u);
 let hash=o.x*0x9e3779b1u+o.y*0x85ebca77u;
 for(var i=0u;i<${BOUND_SLOTS}u;i++){
  let s=base+1u+((hash+i)%${BOUND_SLOTS}u)*8u;let k=atomicLoad(&forms[s]);if(k==0u){break;}
  if(k!=key.x||atomicLoad(&forms[s+1u])!=key.y){continue;}
  let flags=atomicLoad(&forms[s+6u]);if((flags&4u)!=0u){return SourceBound(envelope,4u);}
  if(flags!=1u){return SourceBound(envelope,flags);}
  let lo=vec2f(unorder(~atomicLoad(&forms[s+2u])),unorder(~atomicLoad(&forms[s+3u])));
  let hi=vec2f(unorder(atomicLoad(&forms[s+4u])),unorder(atomicLoad(&forms[s+5u])));
  return SourceBound(vec4f(p.rect.xy+(vec2f(lo.x,hi.y)*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw,p.rect.xy+(vec2f(hi.x,lo.y)*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw),1u);
 }
 return SourceBound(envelope,select(0u,4u,atomicLoad(&forms[base])!=0u));
}
fn uncachedFormRows(form:u32)->f32{let b=sourceBound(form);if(b.state==1u){return max(0.0,b.extent.w-b.extent.y)/17.0;}if(b.state==2u){return 0.0;}return 3.4028234e38;}
fn formRows(form:u32)->f32{
 // Visible forms cache their exact immutable bound height in classifyPixels.
 // A prior B2 owner reached only by nativePosed still uses the full lookup.
 if(form!=0u&&atomicLoad(&forms[form*8u+2u])!=0u){return bitcast<f32>(atomicLoad(&forms[form*8u+1u]));}
 return uncachedFormRows(form);
}
`;}

export const shader=(wordsAt:number,roundsAt:number,laddersAt:number,gapsAt:number,firstRows:number,lastRows:number,curvesAt=0,inkAt=0,archesAt=0,sourceStorage:'private'|'workgroup'='private',flatsAt=0)=>/* wgsl */`
struct P {page:vec4u,rect:vec4f,field:vec4u,worldFromClip:mat4x4f,clipFromWorld:mat4x4f,light:vec4f}
@group(0) @binding(0) var<uniform> p:P;
@group(0) @binding(1) var normalField:texture_2d<f32>;
@group(0) @binding(2) var ownerField:texture_2d<u32>;
// Per page pixel, the line drawn there: bits 0-4 classes, 5-6 weight, 7 steep, 8-9 role, 16-31 form; 0 none.
@group(0) @binding(3) var<storage,read_write> lines:array<u32>;
@group(0) @binding(4) var<storage,read> table:array<u32>;
// A2 (mesh-part-graph PartSources): the face field and each source's face part words.
@group(0) @binding(5) var faceField:texture_2d<u32>;
@group(0) @binding(8) var<storage,read> partLabels:array<u32>;
// The label block of the source under owner o (mesh-part-graph partFaceWords), NONE without a part graph.
fn block(o:vec2u)->u32{if((o.x&0x50000000u)!=${PART_DOMAIN}u){return ${NONE};}return partLabels[o.x&0x0fffffffu];}
// The smooth patch of the face under q, NONE without a part graph.
fn d10Patch(q:vec2i,o:vec2u)->u32{
 let b=block(o);let f=textureLoad(faceField,q,0).x;if(b==${NONE}||f>=0xfffffffeu){return ${NONE};}
 return partLabels[b+5u+2u*(f&0x0fffffffu)];
}
fn rounds(i:u32)->u32{return table[${roundsAt}u+i];}
// A5 grammar: the record of a kind (role, B2 band) at one of its 64 directions and 17 row phases; a word's glyph table.
// A straight upright is a continuous construction, not a stack of
// shoulder accents. The retained flank/band-m record is native | (ink0..15);
// the shoulder/l record has ink3..13 and opens six scanlines between rows.
// Curved passages keep their own complete A5 courses and never call this.
fn record(kind:u32,d:vec2f,phase:u32)->u32{let dir=u32(round(fract(atan2(d.y,d.x)/6.2831853+1.0)*${DIRS}.0))%${DIRS}u;let course=select(kind,6u,d.x==0.0&&d.y!=0.0);return ((((course&3u)*${SIZES}u+((course>>2u)&3u))*${DIRS}u+dir)*${PHASES}u+phase)*${RECORD}u;}
fn words(i:u32)->u32{return table[${wordsAt}u+i];}
@group(0) @binding(6) var<storage,read_write> tape:array<u32>;
// 0 glyphs, 1 clipped glyphs, 2 overflow, 3 chains, then each row's word count, then 32 half-stop bins of lit value.
@group(0) @binding(7) var<storage,read_write> status:array<atomic<u32>>;
@group(0) @binding(10) var depthField:texture_2d<f32>;
@group(0) @binding(9) var colorField:texture_2d<f32>;
// B1: the weights of corners 0 and 1 of the face under each pixel.
@group(0) @binding(13) var cornerField:texture_2d<f32>;
// Pixel classes / row words [pen, word, rank, key], then native words and anchors at p.field.w.
@group(0) @binding(11) var<storage,read_write> pixels:array<u32>;
@group(0) @binding(12) var<storage,read_write> forms:array<atomic<u32>>;
@group(0) @binding(17) var underdrawingField:texture_storage_2d<rgba8unorm,write>;
${D10_LINE_CLASSES}
${b2Wgsl(0,15,16)}
${b6Wgsl}
${boundReader(BOUNDS_AT)}
fn at(x:i32,y:i32)->vec2i{
 let f=vec2f(f32(x)-p.rect.x,f32(y)-p.rect.y)*vec2f(f32(p.field.x),f32(p.field.y))/p.rect.zw;
 return clamp(vec2i(f),vec2i(0),vec2i(i32(p.field.x)-1,i32(p.field.y)-1));
}
fn extent()->vec2f{return vec2f(f32(p.field.x),f32(p.field.y));}
// Bits 0-4 D10 classes, 8-9 role (rim_cap above, return_base below, flank, shoulder for interior
// classes), 16-31 the form. B2 input: each form's projected row extent.
var<workgroup> lightBins:array<atomic<u32>,32>;
var<workgroup> classifyOwner:vec2u;var<workgroup> classifyForm:u32;
var<workgroup> classifyRadiance:atomic<u32>;var<workgroup> classifyChroma:atomic<u32>;
fn classifyPixel(id:vec3u,sharedOwner:vec2u,sharedForm:u32){
 if(id.x>=p.page.x||id.y>=p.page.y){return;}
 let x=i32(id.x);let y=i32(id.y);let q=at(x,y);var word=0u;let c=d10At(q,extent(),p.worldFromClip);
 if(c.on){
  let sameTileOwner=sharedForm!=0u&&all(c.o==sharedOwner);var form=sharedForm;if(!sameTileOwner){form=b2Form(c.o);}let f=form*8u;
  if(form!=0u&&atomicLoad(&forms[f])==0u&&atomicExchange(&forms[f],1u)==0u){
   atomicStore(&forms[f+1u],bitcast<u32>(uncachedFormRows(form)));atomicStore(&forms[f+2u],1u);
   if(arrayLength(&forms)>${FEATURE_PIXELS_AT}u){let source=block(c.o);if(source!=${NONE}){let faces=partLabels[source];let j=partLabels[source+4u+2u*faces];let features=source+5u+select(2u,5u,j>0u)*faces+8u*j;
    let count=partLabels[features];let attached=features+select(1u,5u+4u*count,count>0u);let records=attached+1u+8u*partLabels[attached];let paths=partLabels[records];let tasks=max(paths,partLabels[records+1u+paths*8u]);if(tasks>0u){atomicMax(&forms[${FEATURE_QUEUE_AT+1}u],min(max(paths,(partLabels[records+1u+paths*8u]+${FEATURE_LANES-1}u)/${FEATURE_LANES}u),65535u));atomicStore(&forms[${FEATURE_QUEUE_AT+2}u],1u);let task=atomicAdd(&forms[${FEATURE_QUEUE_AT}u],1u);atomicStore(&forms[${FEATURE_QUEUE_AT+3}u+task],form);}}}
  }
  // The form's brightest lit value; its ONE ink, the hue of its brightest saturated pixel (word 7: log of lit x (1/4 + chroma) << 16
  // | hue 5-6-5); and the histogram of lit value (half stops from 2^-10): D6 tone without a key light reads against its 95th percentile.
  let rgb=max(textureLoad(colorField,q,0).rgb,vec3f(0.0));let lit=dot(rgb,vec3f(.2126,.7152,.0722));let radiance=bitcast<u32>(lit);if(sameTileOwner){if(atomicLoad(&classifyRadiance)<radiance){atomicMax(&classifyRadiance,radiance);}}else if(atomicLoad(&forms[f+6u])<radiance){atomicMax(&forms[f+6u],radiance);}
  let top=max(max(rgb.r,max(rgb.g,rgb.b)),1e-6);let hue=vec3u(round(rgb/top*vec3f(31.0,63.0,31.0)));
  let chroma=(u32(clamp((log2(max(lit*(1.25-min(rgb.r,min(rgb.g,rgb.b))/top),1e-6))+20.0)*1600.0,0.0,65535.0))<<16u)|(hue.r<<11u)|(hue.g<<5u)|hue.b;if(sameTileOwner){if(atomicLoad(&classifyChroma)<chroma){atomicMax(&classifyChroma,chroma);}}else if(atomicLoad(&forms[f+7u])<chroma){atomicMax(&forms[f+7u],chroma);}
  atomicAdd(&lightBins[u32(clamp(floor(log2(max(lit,1e-6))*2.0)+20.0,0.0,31.0))],1u);
  // A6 class from the A2 part graph: the form's source is a round (one capped chain, one smooth patch).
  let source=block(c.o);if(source!=${NONE}){let flags=select(0u,512u,(partLabels[source+3u]&5u)!=0u)|select(0u,4096u,(partLabels[source+3u]&4u)!=0u)|select(0u,1024u,partLabels[source+1u]==6u&&partLabels[source]<=12u)|select(0u,2048u,partLabels[source+2u]==1u);if(flags!=0u&&(atomicLoad(&forms[f+4u])&flags)!=flags){atomicOr(&forms[f+4u],flags);}}
  let classes=d10ClassesAt(q,extent(),p.worldFromClip,c);
  if(classes!=0u&&form!=0u){
   // The form's line bounds, nearest depth and classes seen (bit 0 outline, 1 crease): A6 roundness.
   atomicMax(&forms[f+5u],bitcast<u32>(c.d));
   atomicOr(&forms[f+4u],select(0u,1u,(classes&3u)!=0u)|select(0u,2u,(classes&8u)!=0u));
   let up=!d10Same(c,d10At(at(x,y-1),extent(),p.worldFromClip));let down=!d10Same(c,d10At(at(x,y+1),extent(),p.worldFromClip));
   var role=1u;if((classes&3u)!=0u){role=select(select(2u,0u,up&&!down),3u,down&&!up);}else if((classes&4u)!=0u){role=2u;}
   word=classes|(role<<8u)|(form<<16u);
  }
 }
 pixels[id.y*p.page.x+id.x]=word;
}
// Count the exact same lit pixels, with one global histogram update per
// nonempty workgroup bin instead of contending globally for every pixel.
@compute @workgroup_size(16,16) fn classifyPixels(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
 if(lane<32u){atomicStore(&lightBins[lane],0u);}
 // Most neighbouring pixels share a native source. Resolve the tile's
 // first owner once; every different owner (and every failed lookup) keeps
 // its original exact lookup. No colour/depth/classification is cached.
 if(lane==0u){atomicStore(&classifyRadiance,0u);atomicStore(&classifyChroma,0u);classifyOwner=vec2u(0u);classifyForm=0u;let q=at(i32(id.x),i32(id.y));let owner=textureLoad(ownerField,q,0).xy;if((owner.x|owner.y)!=0u&&textureLoad(depthField,q,0).x>0.0){classifyOwner=owner;classifyForm=b2Form(owner);}}
 workgroupBarrier();classifyPixel(id,classifyOwner,classifyForm);workgroupBarrier();
 // Maxima are commutative u32 reductions; mixed-owner pixels kept their
 // ordinary global updates, and each lit pixel still enters the histogram.
 if(lane==0u&&classifyForm!=0u){let f=classifyForm*8u;let radiance=atomicLoad(&classifyRadiance);let chroma=atomicLoad(&classifyChroma);if(atomicLoad(&forms[f+6u])<radiance){atomicMax(&forms[f+6u],radiance);}if(atomicLoad(&forms[f+7u])<chroma){atomicMax(&forms[f+7u],chroma);}}
 if(lane<32u){let count=atomicLoad(&lightBins[lane]);if(count>0u){atomicAdd(&status[4u+p.page.w+lane],count);}}
}
// Authored feature lines (PartSources.lines: world points [x,y,z,rank], rank < 0 on a line's first point; the block's
// offset at label word 0). A line pixel within 6 px of the surface under it takes class bit 10 (rank 4 and above, a
// principal feature) or 11 (a lesser one) and that surface's form.
fn linePoint(i:u32)->vec4f{return vec4f(bitcast<f32>(partLabels[i]),bitcast<f32>(partLabels[i+1u]),bitcast<f32>(partLabels[i+2u]),bitcast<f32>(partLabels[i+3u]));}
@compute @workgroup_size(64) fn authored(@builtin(global_invocation_id) id:vec3u){
 let b=partLabels[0];if(b==0u||id.x+1u>=partLabels[b]){return;}
 let wa=linePoint(b+1u+id.x*4u);let wb=linePoint(b+5u+id.x*4u);if(wb.w<0.0){return;}
 let ca=p.clipFromWorld*vec4f(wa.xyz,1.0);let cb=p.clipFromWorld*vec4f(wb.xyz,1.0);if(ca.w<=0.0||cb.w<=0.0){return;}
 let pa=p.rect.xy+(ca.xy/ca.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;let pb=p.rect.xy+(cb.xy/cb.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;
 let n=i32(min(ceil(max(abs(pb.x-pa.x),abs(pb.y-pa.y))),512.0));
 for(var k=0;k<=n;k++){
  let t=f32(k)/f32(max(n,1));let c=mix(pa,pb,t);let x=i32(floor(c.x));let y=i32(floor(c.y));
  if(x<0||y<0||u32(x)>=p.page.x||u32(y)>=p.page.y){continue;}
  let q=at(x,y);let d=textureLoad(depthField,q,0).x;if(d<=0.0){continue;}
  let m=vec2f(q)+vec2f(.5);let s=d10Unproject(m,d,extent(),p.worldFromClip);
  if(distance(s,mix(wa.xyz,wb.xyz,t))>6.0*distance(d10Unproject(m+vec2f(1.0,0.0),d,extent(),p.worldFromClip),s)){continue;}
  let bit=select(0x800u,0x400u,abs(wb.w)>=4.0);let i=u32(y)*p.page.x+u32(x);let w=pixels[i];if(w!=0u){pixels[i]=w|bit;continue;}
  let o=d10At(q,extent(),p.worldFromClip);let form=b2Form(o.o);if(o.on&&form!=0u){pixels[i]=bit|256u|(form<<16u);}
 }
}
fn attachedClip(owner:vec2u,at:u32)->vec4f{
 return sourceClip(owner,partLabels[at])*bitcast<f32>(partLabels[at+4u])+sourceClip(owner,partLabels[at+1u])*bitcast<f32>(partLabels[at+5u])+sourceClip(owner,partLabels[at+2u])*bitcast<f32>(partLabels[at+6u]);
}
// Explicit rigid source features are transformed by FOUR native homogeneous supports.
// Their points enter the same selected-line construction as world-authored paths; no glyph is
// chosen per point, and no source/scene name changes the renderer.
@compute @workgroup_size(64) fn sourceFeatures(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){
 let form=atomicLoad(&forms[${FEATURE_QUEUE_AT+3}u+group.x]);if(form==0u||form>=${B2_FORMS}u||atomicLoad(&forms[${POSES_AT}u])!=0u){return;}
 let source=netSource(form);if(source==${NONE}){return;}let faces=partLabels[source];let joints=partLabels[source+4u+2u*faces];
 let features=source+5u+select(2u,5u,joints>0u)*faces+8u*joints;let rigidCount=partLabels[features];let attached=features+select(1u,5u+4u*rigidCount,rigidCount>0u);let count=rigidCount+partLabels[attached];if(count<2u){return;}
 let owner=vec2u(atomicLoad(&b2Held[${B2_FORMS*4}u+form*2u]),atomicLoad(&b2Held[${B2_FORMS*4}u+form*2u+1u]))-vec2u(1u);
 var frame=mat4x4f();if(rigidCount>0u){let c0=sourceClip(owner,partLabels[features+1u]);let c1=sourceClip(owner,partLabels[features+2u]);let c2=sourceClip(owner,partLabels[features+3u]);let c3=sourceClip(owner,partLabels[features+4u]);
 if(c0.w==0.0||c1.w==0.0||c2.w==0.0||c3.w==0.0){return;}frame=mat4x4f(c1-c0,c2-c0,c3-c0,c0);}
 for(var i=local.x;i+1u<count;i+=64u){
  var ca:vec4f;var cb:vec4f;var rank:f32;
  if(i<rigidCount){if(i+1u>=rigidCount){continue;}let a=linePoint(features+5u+4u*i);let b=linePoint(features+9u+4u*i);if(b.w<0.0){continue;}ca=frame*vec4f(a.xyz,1.0);cb=frame*vec4f(b.xyz,1.0);rank=b.w;}
  else{let a=attached+1u+(i-rigidCount)*8u;let b=a+8u;rank=bitcast<f32>(partLabels[b+3u]);if(rank<0.0){continue;}ca=attachedClip(owner,a);cb=attachedClip(owner,b);}
  if(ca.w<=0.0||cb.w<=0.0){continue;}
  let pa=p.rect.xy+(ca.xy/ca.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;let pb=p.rect.xy+(cb.xy/cb.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;
  let length=i32(ceil(max(abs(pb.x-pa.x),abs(pb.y-pa.y))));
  for(var k=0;k<=length;k++){
   let t=f32(k)/f32(max(1,length));let pixel=mix(pa,pb,t);let xy=vec2i(floor(pixel));if(any(xy<vec2i(0))||any(xy>=vec2i(p.page.xy))){continue;}
   let q=at(xy.x,xy.y);let seen=textureLoad(ownerField,q,0).xy;if(any(seen!=owner)){continue;}
   let depth=textureLoad(depthField,q,0).x;if(depth<=0.0){continue;}
   // Interpolate homogeneous endpoints at the perspective-correct line parameter.
   let perspective=t*ca.w/((1.0-t)*cb.w+t*ca.w);let clip=mix(ca,cb,perspective);
   let world=p.worldFromClip*clip;let point=world.xyz/world.w;let surface=d10Unproject(vec2f(q)+vec2f(.5),depth,extent(),p.worldFromClip);
   let eye=d10Unproject(vec2f(q)+vec2f(.5),1.0,extent(),p.worldFromClip);let pixelWidth=distance(surface,d10Unproject(vec2f(q)+vec2f(1.5,.5),depth,extent(),p.worldFromClip));
   if(distance(point,eye)>distance(surface,eye)+2.0*pixelWidth){continue;}
   let at2=u32(xy.y)*p.page.x+u32(xy.x);let bit=select(0x800u,0x400u,abs(rank)>=4.0);atomicOr(&forms[${FEATURE_PIXELS_AT}u+at2],bit|256u|(form<<16u));
  }
 }
}
// Per form: [4 reserved (old pixel extents removed), classes seen | 256 drawn whole | 512 round | 1024 box | 2048 liquid, nearest depth, brightest lit value, ink].
fn formLit(form:u32)->f32{return bitcast<f32>(atomicLoad(&forms[form*8u+6u]));}
// A4's small form: under B2's band l and at most 12 rows wide.
fn small(form:u32)->bool{let b=sourceBound(form);return b.state==1u&&b2Band(form,2u,formRows(form))<2u&&b.extent.z-b.extent.x<=${ROW*12}.0;}
// The classes of a pixel word that B2's band for its form admits, and their weight: 3 an outline (a
// silhouette or depth step, or a contact: where two forms meet), 2 a crease (a sharp mesh edge). The
// n.v contour band and suggestive contours come from shading normals: on faceted or normal-mapped
// surfaces they are facet and texture speckle, so they draw no line.
fn admitted(w:u32)->u32{return (w&31u)&array<u32,3>(7u,15u,31u)[b2Band(w>>16u,(w>>8u)&3u,formRows(w>>16u))];}
fn weightOf(classes:u32)->u32{return select(select(0u,2u,(classes&0xc08u)!=0u),3u,(classes&5u)!=0u);}
// The world point under a page pixel (w 0: none).
fn spot(c:vec2f)->vec4f{let q=at(i32(c.x),i32(c.y));let d=textureLoad(depthField,q,0).x;if(d<=0.0){return vec4f(0.0);}return vec4f(d10Unproject(vec2f(q)+vec2f(.5),d,extent(),p.worldFromClip),1.0);}
fn classPixel(i:u32)->u32{var w=pixels[i];if(arrayLength(&forms)>${FEATURE_PIXELS_AT}u){w|=atomicLoad(&forms[${FEATURE_PIXELS_AT}u+i]);}return w;}
@compute @workgroup_size(16,16) fn orient(@builtin(global_invocation_id) id:vec3u){
 if(id.x>=p.page.x||id.y>=p.page.y){return;}
 let i=id.y*p.page.x+id.x;let w=classPixel(i);var out=0u;var mine=0u;if(w!=0u){mine=admitted(w)&13u;}
 // An authored line where no outline, contact or crease runs. LOD (G3.3): a principal feature from B2's band m up,
 // a lesser one only in band l.
 if(mine==0u&&(w&0xc00u)!=0u){let band=b2Band(w>>16u,1u,formRows(w>>16u));if(band==2u||(band==1u&&(w&0x400u)!=0u)){mine=w&0xc00u;}}
 // A4 (G3.3.5): forms under B2's band l that meet at about one depth (within a quarter) are ONE parent construction. An outline or
 // contact pixel whose other-owner neighbours (2 px left, right, up, down) are all such forms lies inside the group: an interior
 // line of it (weight 2, drawn by rank). Against paper, a band-l form or a far form it is the group's outline.
 var inside=false;
 if((mine&5u)!=0u&&small(w>>16u)){
  let c=d10At(at(i32(id.x),i32(id.y)),extent(),p.worldFromClip);var inner=false;var outer=false;
  for(var k=0;k<4;k++){
   let x=i32(id.x)+(k%2*4-2)*(1-k/2);let y=i32(id.y)+(k%2*4-2)*(k/2);
   if(x<0||y<0||u32(x)>=p.page.x||u32(y)>=p.page.y){continue;}let o=d10At(at(x,y),extent(),p.worldFromClip);
   if(!o.on){outer=true;}else if(any(o.o!=c.o)){if(small(b2Form(o.o))&&abs(o.d-c.d)<=.25*max(o.d,c.d)){inner=true;}else{outer=true;}}
  }
  inside=inner&&!outer;
 }
 if(mine!=0u){
  // An outline's direction comes from outline pixels alone: interior lines beside it do not turn it.
  let weight=select(weightOf(mine),2u,inside);var mask=mine;if((mine&5u)!=0u){mask=mine&5u;}else if((mine&0xc00u)!=0u){mask=0xc00u;}
  var n=0.0;var sx=0.0;var sy=0.0;var sxx=0.0;var sxy=0.0;var syy=0.0;
  for(var dy=-6;dy<=6;dy++){for(var dx=-6;dx<=6;dx++){
   let px=i32(id.x)+dx;let py=i32(id.y)+dy;if(px<0||py<0||u32(px)>=p.page.x||u32(py)>=p.page.y){continue;}
   if((classPixel(u32(py)*p.page.x+u32(px))&mask)==0u){continue;}
   let fx=f32(dx);let fy=f32(dy);n+=1.0;sx+=fx;sy+=fy;sxx+=fx*fx;sxy+=fx*fy;syy+=fy*fy;
  }}
  // A lone pixel is no line (D9: never dots). Selection: interior lines packed closer than one glyph (facet creases,
  // shading speckle) collapse to none: the pixels spread over 2 px to each side of the line (one line of any
  // thickness to 6 px does not; two lines 4 px apart do).
  let mx=sx/n;let my=sy/n;let cxx=sxx/n-mx*mx;let cyy=syy/n-my*my;let cxy=sxy/n-mx*my;
  if(n>=3.0&&(weight==3u||(cxx+cyy)*.5-sqrt((cxx-cyy)*(cxx-cyy)*.25+cxy*cxy)<=4.0)){
   let theta=0.5*atan2(2.0*cxy,cxx-cyy);
   // B6: a diagonal line (22.5-67.5 degrees) takes one held kind per face and diagonal sense (a hexagon's edge is one
   // path); a face's level and upright edges never share a vote.
   let turn=abs(sin(theta));var steep=turn>.61;
   if(turn>.383&&turn<.924){steep=b6Kind(b6Key(vec2f(id.xy),w>>16u,select(7u,8u,sin(2.0*theta)>0.0)),turn);}
   out=(w&0xffff0f1fu)|(weight<<5u)|select(0u,128u,steep)|((u32(round(fract(theta/3.14159265+1.0)*16.0))%16u)<<12u);
   // Selection: a contact or crease within 8 px (one glyph) of its own form's silhouette, across the line, is that outline,
   // drawn once: two parallel lines inside one glyph cannot both be spelled. A face's two edges further apart both draw.
   if((mine&0xc01u)==0u){
    let across=vec2f(-sin(theta),cos(theta));
    for(var k=-8;k<=8;k++){
     let at=vec2i(vec2f(id.xy)+vec2f(.5)+f32(k)*across);if(at.x<0||at.y<0||u32(at.x)>=p.page.x||u32(at.y)>=p.page.y){continue;}
     let o=classPixel(u32(at.y)*p.page.x+u32(at.x));if((o&1u)!=0u&&(o>>16u)==(w>>16u)){out=0u;}
    }
   }
   // A crease or contact turns the surface. Where it runs straight on across the line (world points 12 and 4 px
   // to each side on one line within 6 degrees: a tile seam, a bevel) it is texture. Read from depth, not shading normals.
   if((mine&0xc01u)==0u){
    let u=vec2f(-sin(theta),cos(theta));let c=vec2f(id.xy)+vec2f(.5);
    let a2=spot(c+12.0*u);let a1=spot(c+4.0*u);let b1=spot(c-4.0*u);let b2=spot(c-12.0*u);
    let along=normalize(a1.xyz-a2.xyz);
    // On ONE line: a step between parallel surfaces (a deck over water) is a line.
    if(a2.w*a1.w*b1.w*b2.w>0.0&&dot(along,normalize(b2.xyz-b1.xyz))>.995&&dot(along,normalize(b1.xyz-a1.xyz))>.995){out=0u;}
   }
  }
 }
 lines[i]=out;
 if(out!=0u&&arrayLength(&lines)>=2u*p.page.x*p.page.y){let slot=atomicAdd(&forms[0u],1u);lines[p.page.x*p.page.y+slot]=i;}
}
// A glyph's ink: its form's ONE ink, the form being the nearest surface 6 px to each side and 10 px above and below the glyph's middle (an outline belongs to
// the nearer form): the hue of the form's brightest saturated pixel, darkened to read on white paper; black where that is neutral (chroma
// under 35% of its value: grey under a sky) or dark (under a fifth of the frame's bright level: no hue to read).
fn ink(x:i32,y:i32)->u32{
 var near=0.0;var o=vec2u(0u);
 for(var k=0;k<9;k++){let q=at(x+(k%3-1)*6,y+(k/3-1)*10);let d=textureLoad(depthField,q,0).x;if(d>near){near=d;o=textureLoad(ownerField,q,0).xy;}}
 if(near<=0.0||(o.x|o.y)==0u){return 0xff000000u;}
 return formInk(b2Form(o));
}
fn formInk(form:u32)->u32{
 let w=atomicLoad(&forms[form*8u+7u]);let hue=vec3f(f32((w>>11u)&31u)/31.0,f32((w>>5u)&63u)/63.0,f32(w&31u)/31.0);
 if(formLit(form)<=.2*bright||min(hue.r,min(hue.g,hue.b))>.65){return 0xff000000u;}
 let c=vec3u(round(hue*min(1.0,.4/max(dot(hue,vec3f(.2126,.7152,.0722)),1e-3))*255.0));
 return 0xff000000u|(c.b<<16u)|(c.g<<8u)|c.r;
}
fn emit(x:i32,row:u32,address:u32,colour:u32){
 let i=atomicAdd(&status[0],1u);if(i>=p.field.z){atomicAdd(&status[2],1u);return;}
 let a=i*${GPU_NATIVE_WORD_STRIDE}u;for(var k=0u;k<${GPU_NATIVE_WORD_STRIDE}u;k++){tape[a+k]=0u;}
 tape[a+3u]=u32(max(x,0));tape[a+4u]=row;tape[a+5u]=address;tape[a+10u]=colour;
}
fn protectedPaper(xy:vec2i,form:u32)->bool{
 if(any(xy<vec2i(0))||any(xy>=vec2i(p.page.xy))){return false;}
 if(arrayLength(&forms)<=${FEATURE_PIXELS_AT}u+p.page.x*p.page.y){return false;}
 let word=atomicLoad(&forms[${FEATURE_PIXELS_AT}u+p.page.x*p.page.y+u32(xy.y)*p.page.x+u32(xy.x)]);
 return (word&2u)!=0u&&(word>>16u)==form;
}
fn push(row:i32,pen:i32,word:u32,rank:u32,key:u32)->bool{
 if(row<0||u32(row)>=p.page.w){return false;}
 let n=atomicAdd(&status[4u+u32(row)],1u);if(n>=${ROWCAP}u){atomicAdd(&status[2],1u);return false;}
 let a=(u32(row)*${ROWCAP}u+n)*4u;pixels[a]=bitcast<u32>(pen);pixels[a+1u]=word;pixels[a+2u]=rank;pixels[a+3u]=key;
 let slot=u32(row)*${ROWCAP}u+n;let sourceInfo=p.field.w+8u*p.page.z+slot*3u;pixels[claimSlot(slot+1u)]=0u;
 pixels[sourceInfo]=0u;pixels[sourceInfo+1u]=0u;pixels[sourceInfo+2u]=0u;
 if(featureWriting){
  pixels[sourceInfo]=featureForm;pixels[sourceInfo+1u]=featureDirection|0x80000000u;
  if(featureWholeWord){featureArcClaim=slot+1u;pixels[sourceInfo+1u]|=0x20000000u;pixels[sourceInfo+2u]=featureArcClaim;}
  else if(featureFallback&&featureArcClaim!=0u){pixels[sourceInfo+1u]|=0x08000000u;pixels[sourceInfo+2u]=featureArcClaim;}
 }
 else if(nativeCrease){pixels[sourceInfo]=nativeForm;pixels[sourceInfo+1u]=nativeDirection|0x40000000u;}
 if((word&0xc0000000u)==0xc0000000u){pixels[sourceInfo+1u]|=0x10000000u;}return true;
}
var<${sourceStorage}> Q:array<vec2f,${CHAIN}>;var<private> seq:u32;var<private> feature:u32;
// A row word: a round glyph (bit 31), a ladder/anchor entry (bit 30: bits 0-11 the entry, a falling/rising full-row width or
// 2 x LADDER_WIDTHS + an anchor glyph, 12-17 its first kept glyph, 18-24 the kept glyphs), or a grammar word (0-11, its unit repeated over the glyphs in 18-29).
fn ladder(i:u32)->u32{return table[${laddersAt}u+i];}
fn claimSlot(token:u32)->u32{return p.field.w+8u*p.page.z+3u*p.page.w*${ROWCAP}u+token-1u;}
var<private> featureWholeWord:bool;var<private> featureFallback:bool;var<private> featureArcClaim:u32;
var<private> featureWriting:bool;var<private> featureWrote:bool;var<private> featureDirection:u32;
var<private> nativeCrease:bool;var<private> nativeForm:u32;var<private> nativeDirection:u32;
fn directionBin(delta:vec2f)->u32{return u32(round(fract(atan2(delta.y,delta.x)/3.14159265+1.0)*16.0))%16u;}
fn glyphInk(address:u32)->vec4i{let at=${inkAt}u+address*4u;return bitcast<vec4i>(vec4u(table[at],table[at+1u],table[at+2u],table[at+3u]));}
// Coverage comes from the final native pen and intact font ink bounds. A
// neighbouring parallel crease is redundant only within one glyph width.
// A conflict between source owners protects both rather than merging IDs.
fn coverFeatureGlyph(row:i32,pen:i32,address:u32,form:u32,direction:u32){
 if(arrayLength(&forms)<=${FEATURE_PIXELS_AT}u){return;}let ink=glyphInk(address);if(any(ink.zw<=ink.xy)){return;}
 let lo=max(vec2i(0),vec2i(pen,row*${ROW})+ink.xy-vec2i(8));let hi=min(vec2i(p.page.xy),vec2i(pen,row*${ROW})+ink.zw+vec2i(8));
 for(var y=lo.y;y<hi.y;y++){for(var x=lo.x;x<hi.x;x++){
  let i=${FEATURE_PIXELS_AT}u+u32(y)*p.page.x+u32(x);var old=atomicLoad(&forms[i]);
  loop{let owner=old>>16u;if(owner==65535u){break;}let bit=1u<<direction;
   if(owner==form){if((old&bit)==0u){atomicOr(&forms[i],bit);}break;}
   if(owner!=0u){atomicOr(&forms[i],0xffff0000u);break;}
   let changed=atomicCompareExchangeWeak(&forms[i],0u,(form<<16u)|bit);if(changed.exchanged){break;}old=changed.old_value;
  }
 }}
}
fn glyphCovered(row:u32,pen:i32,address:u32,form:u32,direction:u32)->bool{
 if(arrayLength(&forms)<=${FEATURE_PIXELS_AT}u){return false;}let ink=glyphInk(address);if(any(ink.zw<=ink.xy)){return false;}
 let lo=max(vec2i(0),vec2i(pen,i32(row)*${ROW})+ink.xy);let hi=min(vec2i(p.page.xy),vec2i(pen,i32(row)*${ROW})+ink.zw);
 let mask=(1u<<direction)|(1u<<((direction+1u)&15u))|(1u<<((direction+15u)&15u));
 for(var y=lo.y;y<hi.y;y++){for(var x=lo.x;x<hi.x;x++){
  let covered=atomicLoad(&forms[${FEATURE_PIXELS_AT}u+u32(y)*p.page.x+u32(x)]);if((covered>>16u)!=form||(covered&mask)==0u){return false;}
 }}return all(hi>lo);
}
fn put(row:i32,pen:i32,word:u32,rank:u32,key:u32)->bool{let placed=push(row,pen,word,rank,key|min(seq,4095u));seq++;if(featureWriting&&placed){featureWrote=true;}return placed;}
// One run a -> b of a shallow line: ONE A5 lookup, its unit repeated.
fn run(a:vec2f,b:vec2f,kind:u32,rank:u32,key:u32){
 let d=b-a;let lo=min(a,b);let hi=max(a,b);let mid=(a+b)*.5;
 // A5/A6 item 1: a shallow slope is ONE ladder (its full-row width); only the run's two ends clip it,
 // at whole glyphs. A rise under one ladder level (3 px: '＿' 16, ',' 13, '-' 9, '´' 3) is a flat run.
 let full=abs(d.x)*${ROW}.0/max(abs(d.y),1e-3);
 if(full<${LADDER_WIDTHS}.0&&abs(d.y)>=3.0){
  let rising=d.x*d.y<0.0;var at=u32(round(full))+select(0u,${LADDER_WIDTHS}u,rising);
  // B6: the held ladder stays while the slope's row width is within 3 px of it.
  let held=b6Key(a,feature,3u);let old=b6Held(held);if(old!=${NONE}&&old/${LADDER_WIDTHS}u==at/${LADDER_WIDTHS}u&&abs(i32(old)-i32(at))<=3){at=old;}b6Keep(held,at);let count=ladder(at*${1+2*LADDER_GLYPHS}u);
  for(var row=i32(floor(lo.y/${ROW}.0));row<=i32(floor(hi.y/${ROW}.0));row++){
   let top=f32(row*${ROW});var x=a.x+(select(top,top+${ROW}.0,rising)-a.y)*d.x/d.y;var first=99u;var last=0u;var pen=0.0;
   for(var g=0u;g<count;g++){let w=f32(ladder(at*${1+2*LADDER_GLYPHS}u+2u+2u*g));if(x+w*.5>=lo.x&&x+w*.5<=hi.x){if(first==99u){first=g;pen=x;}last=g;}x+=w;}
   if(first!=99u){put(row,i32(round(pen)),0x40000000u|at|(first<<12u)|((last+1u-first)<<18u),rank,key);}
  }
  return;
 }
 // One complete native level unit, compiled for row phase. Visibility
 // changes its whole-unit count, never its spelling or left-end phase.
 let row=i32(floor(mid.y/${ROW}.0));let py=mid.y-f32(row*${ROW});var phase=u32(clamp(py,0.0,16.0));
 let hold=b6Key(a,feature,4u);let old=b6Held(hold);if(old<${PHASES}u&&abs(py-f32(old)-.5)<=2.5){phase=old;}else{b6Keep(hold,phase);}
 let r=${flatsAt}u+phase*${FLAT_RECORD}u;
 let unit=table[r]-1u;let advance=max(1,i32(table[r+1u]));
 let x=i32(round(lo.x));let end=i32(round(hi.x));let count=u32(max(end-x+advance/2,0)/advance);
 if(count>0u){put(row+bitcast<i32>(table[r+2u]),x+bitcast<i32>(table[r+3u]),unit|(min(count,4095u)<<18u),rank,key);}
 else{
  let oldRecord=record(kind,vec2f(1.0,0.0),phase);let oldUnit=table[oldRecord]-1u;let oldAdvance=max(1,i32(table[oldRecord+2u]));var total=u32(max(end-x,0)/oldAdvance)*table[oldRecord+1u];var rest=max(end-x,0)%oldAdvance;
  for(var g=0u;g<table[oldRecord+1u];g++){let width=i32(words(oldUnit*${WORD}u+1u+${GLYPHS}u+g));if(rest*2<width){break;}rest-=width;total++;}
  if(total>0u){put(row+bitcast<i32>(table[oldRecord+3u]),x,oldUnit|(min(total,4095u)<<18u),rank,key);}
 }
}
// Conservative complete-tail proof, not a new line fit. In the full
// chord's coordinates every point is within1px and advances monotonically.
// Each original prefix chord therefore stays within2px of its points
// (|v_j-t*v_k|<=2), below BOTH existing2.5/3px tests. The old greedy loop
// would reach the very same endpoint. Other paths keep that loop unchanged.
fn straightTail(start:u32,n:u32)->bool{
 if(start+2u>=n){return false;}let delta=Q[n-1u]-Q[start];let square=dot(delta,delta);if(!(square>1e-6&&square<=3.4028234e38)){return false;}let span=sqrt(square);var previous=0.0;
 for(var j=start+1u;j<n;j++){
  let v=Q[j]-Q[start];let along=dot(v,delta);
  if(!(along>=previous&&along<=square&&abs(v.x*delta.y-v.y*delta.x)<=span)){return false;}
  if(j==start+1u&&!(along>=.01*span)){return false;}previous=along;
 }
 return true;
}
// Q[0..n) -> runs: each run is the longest stretch whose points all lie within 3 px (one ladder
// level) of its chord.
fn play(n:u32,kind:u32,rank:u32,key:u32){
 var s=0u;
 loop{
  if(s+1u>=n){break;}
  var e=s+1u;
  if(straightTail(s,n)){e=n-1u;}else{loop{
   if(e+1u>=n){break;}let a=Q[s];let t=normalize(Q[e+1u]-a+vec2f(1e-5,0.0));var fits=true;
   for(var j=s+1u;j<=e;j++){let o=Q[j]-a;if(abs(o.x*t.y-o.y*t.x)>3.0){fits=false;break;}}
   if(!fits){break;}e++;
  }
  }
  if(distance(Q[s],Q[e])>=.5){run(Q[s],Q[e],kind,rank,key);}
  s=e;
 }
}

// Source polylines keep their immutable path identity through visibility and
// whole-run grammar playback. The page is a destination, never a new path ID.
var<${sourceStorage}> featureParameter:array<f32,${CHAIN}>;var<private> featureBase:u32;
var<private> featureRole:u32;var<private> featureVisibleStart:f32;var<private> featureVisibleEnd:f32;var<private> featureN:u32;var<private> featureForm:u32;var<private> featureRank:f32;var<private> featureKey:u32;
fn featureRun(a:vec2f,b:vec2f,anchor:u32){
 feature=(featureBase^(anchor*0x85ebca77u))|1u;
 let delta=b-a;let span=length(delta);if(span<1.0){return;}featureDirection=directionBin(delta);
 let form=featureForm;let band=b2Band(form,featureRole,formRows(form));if(band==0u&&featureRank<4.0){return;}
 // Original authored importance belongs to the whole path, not the
 // length of whichever chord survived this frame's visibility. A defining
 // feature outranks an incidental mesh crease; anchors retain first place.
 let priority=select(select(32000u,64000u,featureRank>=3.0),99000u,featureRank>=4.0);
 let rank=min(99999u,max(priority,rankOf(2u,i32(span),i32(a.x),i32(a.y),abs(delta.y)>abs(delta.x))*select(2u,4u,featureRank>=4.0)));
 if(abs(delta.y)>=3.0&&abs(delta.x)*${ROW}.0<=34.0*abs(delta.y)){
  let top=select(a,b,a.y>b.y);let low=select(b,a,a.y>b.y);var lean=(low.x-top.x)/(low.y-top.y)*${ROW}.0;
  let hold=((feature*0x9e3779b1u)^featureKey)|1u;let held=b6Held(hold);if(held!=${NONE}&&abs(bitcast<f32>(held)-lean)<=2.0){lean=bitcast<f32>(held);}else{b6Keep(hold,bitcast<u32>(lean));}
  let g=record(featureRole|(max(band,1u)<<2u),vec2f(select(lean,0.0,abs(lean)<=3.0),${ROW}.0),8u);
  for(var row=i32(floor(top.y/${ROW}.0));row<=i32(floor(low.y/${ROW}.0));row++){
   let y=f32(row*${ROW})+8.5;let first=max(top.y,f32(row*${ROW}));let last=min(low.y,f32((row+1)*${ROW}));if(last-first<3.0){continue;}
   let x=top.x+(clamp(y,top.y,low.y)-top.y)*(low.x-top.x)/(low.y-top.y);
   put(row,i32(round(x))+bitcast<i32>(table[g+8u]),(table[g]-1u)|(table[g+1u]<<18u),rank,featureKey);
  }
 }else{run(a,b,featureRole|(band<<2u)|(2u<<4u),rank,featureKey);}
}
// A maximal smooth, y-monotone source feature is ONE open curved
// passage. Classification and phase use the COMPLETE source interval;
// visibility then removes rows without re-spelling the surviving curve.
var<${sourceStorage}> curveQ:array<vec2f,${CHAIN}>;var<private> curveN:u32;var<private> curveValid:bool;var<private> curveReady:bool;
var<private> curveShape:u32;var<private> curveFirstRow:f32;var<private> curveRows:f32;var<private> curveCompiled:u32;
fn curvePoint(clip:vec4f){
 if(curveN>=${CHAIN}u||clip.w<=0.0||!all(abs(clip)<=vec4f(3.4028234e38))){curveValid=false;return;}
 let point=p.rect.xy+(clip.xy/clip.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;
 if(!all(abs(point)<=vec2f(3.4028234e38))){curveValid=false;return;}curveQ[curveN]=point;curveN++;
}
// A shallow cap or bowl is one COMPLETE retained native word. The full
// source path defines its extent/phase before visibility; a cut fragment
// keeps incumbent source runs instead of being respelled as a new arch.
var<private> arcReady:bool;var<private> arcRecord:u32;var<private> arcPen:i32;var<private> arcRow:i32;var<private> arcStart:f32;var<private> arcEnd:f32;
fn prepareFeatureArc(firstParameter:f32,lastParameter:f32)->bool{
 if(!curveValid||curveN<3u){return false;}let first=curveQ[0];let last=curveQ[curveN-1u];let direction=sign(last.x-first.x);let width=abs(last.x-first.x);
 if(width<${ARCH_WIDTH_MIN}.0||width>${ARCH_WIDTH_MAX}.0||abs(last.y-first.y)>6.0){return false;}
 var lo=first.y;var hi=first.y;
 for(var i=1u;i<curveN;i++){if((curveQ[i].x-curveQ[i-1u].x)*direction<-.25){return false;}lo=min(lo,curveQ[i].y);hi=max(hi,curveQ[i].y);}
 let ends=(first.y+last.y)*.5;let rise=ends-lo;let fall=hi-ends;var side=0u;var height=rise;
 let endTilt=abs(last.y-first.y)*.5+.5;
 if(rise>=1.0&&fall<=max(1.0,endTilt)){}else if(fall>=1.0&&rise<=max(1.0,endTilt)){side=1u;height=fall;}else{return false;}
 if(height>${ARCH_HEIGHT_MAX}.0){return false;}let left=min(first.x,last.x);
 for(var i=0u;i<curveN;i++){let t=clamp((curveQ[i].x-left)/width,0.0,1.0);let bend=(2.0*t-1.0)*(2.0*t-1.0);let y=lo+height*select(bend,1.0-bend,side==1u);if(abs(curveQ[i].y-y)>3.0){return false;}}
 let w=u32(round(width));let h=u32(clamp(round(height),1.0,${ARCH_HEIGHT_MAX}.0));let phase=u32(clamp(floor(lo)-floor(lo/${ROW}.0)*${ROW}.0,0.0,16.0));
 var profile=(((side*${ARCH_WIDTHS}u+w-${ARCH_WIDTH_MIN}u)*${ARCH_HEIGHT_MAX}u+h-1u)*${PHASES}u+phase);
 let hold=(featureBase^0x165667b1u)|1u;let held=b6Held(hold);
 if(held<${ARCH_PROFILES}u){let oldPhase=held%${PHASES}u;let oldHeight=(held/${PHASES}u)%${ARCH_HEIGHT_MAX}u+1u;let oldWidth=(held/${PHASES*ARCH_HEIGHT_MAX}u)%${ARCH_WIDTHS}u+${ARCH_WIDTH_MIN}u;let oldSide=held/${PHASES*ARCH_HEIGHT_MAX*ARCH_WIDTHS}u;
  if(oldSide==side&&abs(i32(oldWidth)-i32(w))<=2&&abs(i32(oldHeight)-i32(h))<=1&&abs(i32(oldPhase)-i32(phase))<=2&&table[${archesAt}u+held*${ARCH_RECORD}u]!=0u){profile=held;}
 }
 let at=${archesAt}u+profile*${ARCH_RECORD}u;if(table[at]==0u){return false;}b6Keep(hold,profile);
 arcRecord=at;arcPen=i32(round(left))+bitcast<i32>(table[at+1u]);arcRow=i32(floor(lo/${ROW}.0))+bitcast<i32>(table[at+2u]);arcStart=firstParameter;arcEnd=lastParameter;return true;
}
// A terminal hook is one compiled returning word joined to its original
// straight stem. The whole path decides the construction before visibility;
// no character is elected independently at a local tangent.
fn prepareFeatureHook(firstParameter:f32,lastParameter:f32)->bool{
 if(!curveValid||curveN<5u){return false;}let first=curveQ[0];let last=curveQ[curveN-1u];var low=0u;var bottom=first.y;
 for(var i=1u;i<curveN;i++){if(curveQ[i].y>bottom){low=i;bottom=curveQ[i].y;}}
 if(low+1u>=curveN||bottom-last.y<2.0){return false;}var start=0u;
 // Last excluded point plus one is the complete terminal suffix. A bounded
 // forward scan avoids native compiler failures on unsigned reverse walks.
 for(var i=0u;i<low;i++){if(bottom-curveQ[i].y>${HOOK_HEIGHT_MAX+.5}){start=i+1u;}}
 if(start==0u||curveN-start<4u){return false;}let entry=curveQ[start];let width=last.x-entry.x;let height=bottom-entry.y;
 if(width<${HOOK_WIDTH_MIN}.0||width>${HOOK_WIDTH_MAX}.0||height<${HOOK_HEIGHT_MIN}.0||height>${HOOK_HEIGHT_MAX}.0||entry.y-first.y<${ROW}.0){return false;}
 let rise=(bottom-last.y)/height;if(rise<.25||rise>.75){return false;}
 let stem=entry-first;let stemLength=length(stem);if(abs(stem.x)>5.0){return false;}
 var stemY=first.y;
 for(var i=1u;i<=start;i++){let q=curveQ[i];let v=q-first;if(q.y<stemY-.25||abs(v.x*stem.y-v.y*stem.x)>2.5*stemLength){return false;}stemY=max(stemY,q.y);}
 var hookX=entry.x;var hookY=entry.y;
 for(var i=start;i<curveN;i++){
  let point=curveQ[i];let q=point-entry;
  if(i<=low){if(point.y<hookY-.25){return false;}hookY=max(hookY,point.y);}else{if(point.y>hookY+.25){return false;}hookY=min(hookY,point.y);}
  if(point.x<hookX-.25){return false;}hookX=max(hookX,point.x);if(q.x<-.25||q.x>width+.25){return false;}
  let t=sqrt(clamp(q.x/width,0.0,1.0));let expected=height*(3.4142136*t-2.9142136*t*t);
  // Use a point on the same complete curve at either coordinate. A vertical
  // residual alone wrongly rejects steep incoming turns close to the curve.
  let root=sqrt(max(0.0,3.4142136*3.4142136-4.0*2.9142136*q.y/height));
  let along=(3.4142136+select(-root,root,i>low))/(2.0*2.9142136);let across=width*along*along;
  if(!(q.x<=2.0&&q.y>=0.0&&q.y<=height*.8)&&abs(q.y-expected)>4.5&&(along<0.0||along>1.0||abs(q.x-across)>4.5)){return false;}
 }
 let w=u32(round(width));let h=u32(round(height));let top=entry.y;let phase=u32(clamp(floor(top)-floor(top/${ROW}.0)*${ROW}.0,0.0,16.0));
 var profile=((w-${HOOK_WIDTH_MIN}u)*${HOOK_HEIGHTS}u+h-${HOOK_HEIGHT_MIN}u)*${PHASES}u+phase;let hold=(featureBase^0x68e31da4u)|1u;let held=b6Held(hold);
 if(held<${HOOK_PROFILES}u){let oldPhase=held%${PHASES}u;let oldHeight=(held/${PHASES}u)%${HOOK_HEIGHTS}u+${HOOK_HEIGHT_MIN}u;let oldWidth=held/${PHASES*HOOK_HEIGHTS}u+${HOOK_WIDTH_MIN}u;if(abs(i32(oldWidth)-i32(w))<=2&&abs(i32(oldHeight)-i32(h))<=1&&abs(i32(oldPhase)-i32(phase))<=2&&table[${archesAt}u+${HOOK_AT}u+held*${ARCH_RECORD}u]!=0u){profile=held;}}
 let at=${archesAt}u+${HOOK_AT}u+profile*${ARCH_RECORD}u;if(table[at]==0u){return false;}b6Keep(hold,profile);
 arcRecord=at;arcPen=i32(round(entry.x))+bitcast<i32>(table[at+1u]);arcRow=i32(floor(top/${ROW}.0))+bitcast<i32>(table[at+2u]);arcStart=firstParameter+f32(start);arcEnd=lastParameter;return true;
}
fn featureArc()->bool{
 if(!arcReady||featureN<2u||featureVisibleStart>arcStart+.01||featureVisibleEnd<arcEnd-.01){return false;}
 if(featureRank<4.0&&b2Band(featureForm,featureRole,formRows(featureForm))==0u){return false;}
 let word=table[arcRecord]-1u;let rank=select(select(32000u,64000u,featureRank>=3.0),99000u,featureRank>=4.0);featureDirection=directionBin(Q[featureN-1u]-Q[0]);
 featureWholeWord=true;let queued=put(arcRow,arcPen,word|(words(word*${WORD}u)<<18u),rank,featureKey);featureWholeWord=false;return queued;
}
fn curveLean(v:f32)->u32{return select(select(select(select(0u,1u,v>=-16.0),2u,v>=-4.0),3u,v>=4.0),4u,v>=16.0);}
fn curveHolds(bin:u32,lean:f32)->bool{
 let low=array<f32,5>(-3.4028234e38,-16.0,-4.0,4.0,16.0)[bin];
 let high=array<f32,5>(-16.0,-4.0,4.0,16.0,3.4028234e38)[bin];return lean>=low-2.0&&lean<=high+2.0;
}
// Access private source arrays directly. Passing a pointer to the complete
// array can make native shader compilers materialize a whole-array argument
// for each interpolation inside the curve loops.
fn projectedPoint(full:bool,index:u32)->vec2f{if(full){return curveQ[index];}return Q[index];}
fn projectedX(full:bool,count:u32,down:f32,y:f32)->f32{
 var segment=0u;loop{if(segment+2u>=count){break;}let next=projectedPoint(full,select(segment+1u,count-2u-segment,down<0.0));if(next.y>=y){break;}segment++;}
 let a=projectedPoint(full,select(segment,count-1u-segment,down<0.0));let b=projectedPoint(full,select(segment+1u,count-2u-segment,down<0.0));return mix(a.x,b.x,clamp((y-a.y)/max(b.y-a.y,1e-3),0.0,1.0));
}
fn prepareFeatureCurve()->bool{
 // The open side-course bank owns shoulders and flanks. Caps and returns
 // keep their complete role-specific path runs, never a flank respelling.
 if(featureRole==0u||featureRole==3u){return false;}
 if(!curveValid||curveN<3u){return false;}let first=curveQ[0];let last=curveQ[curveN-1u];let delta=last-first;let span=length(delta);if(!(span<=3.4028234e38)){return false;}
 if(abs(delta.y)<${ROW*1.5}){return false;}let down=sign(delta.y);var deviation=0.0;var frontier=first.y*down;
 for(var k=1u;k<curveN;k++){
  let progress=curveQ[k].y*down;if(progress<frontier-.25){return false;}frontier=max(frontier,progress);
  if(k+1u<curveN){let a=curveQ[k]-curveQ[k-1u];let b=curveQ[k+1u]-curveQ[k];let scale=length(a)*length(b);if(!(scale<=3.4028234e38)){return false;}if(dot(a,b)<.7071*scale){return false;}

  }
  let v=curveQ[k]-first;deviation=max(deviation,abs(v.x*delta.y-v.y*delta.x)/length(delta));
 }
 if(deviation<=2.5){return false;}
 var a=1u;loop{if(a+1u>=curveN||abs(curveQ[a].y-first.y)>=${ROW}.0){break;}a++;}
 var b=curveN-2u;loop{if(b==0u||abs(last.y-curveQ[b].y)>=${ROW}.0){break;}b--;}
 let startLean=(curveQ[a].x-first.x)/max(abs(curveQ[a].y-first.y),1e-3)*down*${ROW}.0;
 let endLean=(last.x-curveQ[b].x)/max(abs(last.y-curveQ[b].y),1e-3)*down*${ROW}.0;
 var top=first;var bottom=last;var head=startLean;var tail=endLean;
 if(down<0.0){top=last;bottom=first;head=endLean;tail=startLean;}
 let middleY=(top.y+bottom.y)*.5;let before=max(top.y,middleY-${ROW*.5});let after=min(bottom.y,middleY+${ROW*.5});
 let middle=(projectedX(true,curveN,down,after)-projectedX(true,curveN,down,before))/max(after-before,1e-3)*${ROW}.0;
 // Equal entry and exit leans do not make an S course straight: its
 // middle turn is part of the complete construction too.
 if(abs(head-middle)<3.0&&abs(middle-tail)<3.0){return false;}
 // Validate the complete course at native half-row intervals. Fine source
 // tessellation cannot invent or hide an opposite middle bend. S courses
 // are explicit complete A5 passages with a middle lean of their own.
 let samples=u32(clamp(floor((bottom.y-top.y)/${ROW*.5}),2.0,64.0));var previousX=top.x;var previousY=top.y;
 for(var sample=1u;sample<=samples;sample++){
  let y=mix(top.y,bottom.y,f32(sample)/f32(samples));let x=projectedX(true,curveN,down,y);let actual=(x-previousX)/max(y-previousY,1e-3)*${ROW}.0;
  let t=(f32(sample)-.5)/f32(samples);let expected=select(mix(middle,tail,(t-.5)*2.0),mix(head,middle,t*2.0),t<=.5);
  if(actual*expected<0.0&&min(abs(actual),abs(expected))>3.0){return false;}previousX=x;previousY=y;
 }
 var h=curveLean(head);var m=curveLean(middle);var t=curveLean(tail);let hold=(featureBase^0x27d4eb2fu)|1u;let held=b6Held(hold);
 if(held<125u){if(curveHolds(held/25u,head)){h=held/25u;}if(curveHolds((held/5u)%5u,middle)){m=(held/5u)%5u;}if(curveHolds(held%5u,tail)){t=held%5u;}}
 let side=select(1u,0u,tail>head);curveShape=((side*${CURVE_LEVELS}u+h)*${CURVE_LEVELS}u+m)*${CURVE_LEVELS}u+t;
 curveFirstRow=floor(top.y/${ROW}.0);curveRows=max(2.0,floor(bottom.y/${ROW}.0)-curveFirstRow+1.0);
 // These resident passages have exact native row heights. Larger sources
 // retain complete incumbent path playback rather than stretch a passage.
 if(curveRows>${CURVE_MAX_ROWS}.0){return false;}curveCompiled=u32(curveRows);
 let slopes=array<f32,5>(-24.0,-8.0,0.0,8.0,24.0);
 for(var row=0u;row<curveCompiled;row++){
  let low=max(top.y,(curveFirstRow+f32(row))*${ROW}.0);let high=min(bottom.y,(curveFirstRow+f32(row)+1.0)*${ROW}.0);if(high-low<3.0){continue;}
  let actual=(projectedX(true,curveN,down,high)-projectedX(true,curveN,down,low))/max(high-low,1e-3)*${ROW}.0;if(abs(actual)>34.0){continue;}
  let phase=f32(row)/f32(curveCompiled-1u);let selected=select(mix(slopes[m],slopes[t],(phase-.5)*2.0),mix(slopes[h],slopes[m],phase*2.0),phase<=.5);
  if(actual*selected<0.0&&min(abs(actual),abs(selected))>3.0){return false;}
 }
 b6Keep(hold,h*25u+m*5u+t);return true;
}
fn featureCurve()->bool{
 if(!curveReady||featureN<2u){return false;}if(featureRank<4.0&&b2Band(featureForm,featureRole,formRows(featureForm))==0u){return false;}
 let first=Q[0];let last=Q[featureN-1u];let down=sign(last.y-first.y);let top=select(first,last,down<0.0);let bottom=select(last,first,down<0.0);
 let firstRow=i32(floor(top.y/${ROW}.0));let lastRow=i32(floor(bottom.y/${ROW}.0));
 let base=${curvesAt}u+curveShape*${CURVE_STRIDE}u+(curveCompiled-1u)*curveCompiled/2u-1u;
 let priority=select(select(32000u,64000u,featureRank>=3.0),99000u,featureRank>=4.0);feature=featureBase;
 for(var row=firstRow;row<=lastRow;row++){
  let rowStartY=max(top.y,f32(row*${ROW}));let rowEndY=min(bottom.y,f32((row+1)*${ROW}));if(rowEndY-rowStartY<3.0){continue;}
  let a=vec2f(projectedX(false,featureN,down,rowStartY),rowStartY);let b=vec2f(projectedX(false,featureN,down,rowEndY),rowEndY);featureDirection=directionBin(b-a);
  if(abs(b.x-a.x)*${ROW}.0>34.0*(rowEndY-rowStartY)){let band=b2Band(featureForm,featureRole,formRows(featureForm));run(a,b,featureRole|(band<<2u)|(2u<<4u),priority,featureKey);continue;}
  let y=clamp(f32(row*${ROW})+8.5,top.y,bottom.y);let x=projectedX(false,featureN,down,y);
  let at=u32(clamp(floor((f32(row)-curveFirstRow)*f32(curveCompiled-1u)/max(curveRows-1.0,1.0)),0.0,f32(curveCompiled-1u)));let word=table[base+at];
  put(row,i32(round(x))+bitcast<i32>(words(word*${WORD}u+${WORD-1}u)),word|(words(word*${WORD}u)<<18u),priority,featureKey);
 }
 return featureWrote;
}
fn featureFlush(){
 featureWriting=true;featureWrote=false;featureFallback=false;featureArc();if(featureCurve()){featureWriting=false;featureN=0u;return;}
 var start=0u;
 loop{if(start+1u>=featureN){break;}var end=start+1u;
  if(straightTail(start,featureN)){end=featureN-1u;}else{loop{if(end+1u>=featureN){break;}let delta=Q[end+1u]-Q[start];let length2=dot(delta,delta);var fits=length2>1e-6;
   for(var j=start+1u;j<=end;j++){let v=Q[j]-Q[start];if(abs(v.x*delta.y-v.y*delta.x)>2.5*sqrt(length2)){fits=false;break;}}
   if(!fits){break;}end++;
  }
  }
  featureFallback=featureArcClaim!=0u&&featureParameter[start]>=arcStart-.01;
  featureRun(Q[start],Q[end],u32(floor(featureParameter[start])));start=end;
 }
 featureFallback=false;featureWriting=false;featureN=0u;
}
// Homogeneous view clipping retains the original segment's parameter; no
// behind-eye endpoint creates an unbounded screen walk.
${SOURCE_VISIBILITY}
// Samples are consumed in their original order. Only visibility evaluation
// is parallel; path cuts, anchors, words and native row order are unchanged.
var<private> segmentVisibleSamples:u32;
fn consumeFeatureSample(sample:FeatureSample){
 if(sample.valid==0u){featureFlush();segmentVisibleSamples=0u;return;}
 let point=sample.point;let xy=vec2i(floor(point));
 if(textureDimensions(underdrawingField).x>1u){atomicOr(&forms[${FEATURE_PIXELS_AT}u+p.page.x*p.page.y+u32(xy.y)*p.page.x+u32(xy.x)],1u);}
 if(featureForm==0u){featureForm=b2Form(sample.owner);}if(featureForm==0u){return;}
 let parameter=sample.parameter;if(featureN==0u){featureVisibleStart=parameter;}featureVisibleEnd=parameter;
 if(featureN>0u&&distance(Q[featureN-1u],point)<.5){segmentVisibleSamples=max(segmentVisibleSamples,1u);return;}
 if(segmentVisibleSamples>=2u&&featureN>=2u){Q[featureN-1u]=point;featureParameter[featureN-1u]=parameter;return;}
 Q[featureN]=point;featureParameter[featureN]=parameter;featureN++;segmentVisibleSamples++;
 if(featureN>=${CHAIN}u){let last=Q[featureN-1u];let anchor=featureParameter[featureN-1u];featureFlush();Q[0]=last;featureParameter[0]=anchor;featureVisibleStart=anchor;featureVisibleEnd=anchor;featureN=1u;segmentVisibleSamples=1u;}
}
fn featureSegment(originalA:vec4f,originalB:vec4f,owner:vec2u,exact:bool,sourceSegment:u32){
 let bounds=featureBounds(originalA,originalB);if(bounds.valid==0u){featureFlush();return;}segmentVisibleSamples=0u;
 for(var k=0u;k<=bounds.samples;k++){consumeFeatureSample(featureSample(bounds,k,owner,exact,sourceSegment));}
}
var<workgroup> featureSampleBlock:array<FeatureSample,${FEATURE_LANES}>;
fn cooperativeFeatureSegment(originalA:vec4f,originalB:vec4f,owner:vec2u,sourceSegment:u32,lane:u32){
 let bounds=featureBounds(originalA,originalB);
 // A valid block's producer barrier also completes every lane's clip read.
 // Invalid segments have no such block, so rendezvous before returning.
 if(bounds.valid==0u){workgroupBarrier();if(lane==0u){featureFlush();}return;}
 if(lane==0u){segmentVisibleSamples=0u;}
 for(var block=0u;block<=bounds.samples;block+=${FEATURE_LANES}u){
  let k=block+lane;if(k<=bounds.samples){featureSampleBlock[lane]=featureSample(bounds,k,owner,true,sourceSegment);}
  workgroupBarrier();
  if(lane==0u){for(var item=0u;item<${FEATURE_LANES}u&&block+item<=bounds.samples;item++){consumeFeatureSample(featureSampleBlock[item]);}}
  // The final block is followed by the next clip broadcast or path-end
  // barrier in sourceConstruct; intermediate blocks must fence reuse here.
  if(block+${FEATURE_LANES}u<=bounds.samples){workgroupBarrier();}
 }
}
// Authored bounded tone is a source-attached constant pattern. It enters
// after structural words and retains the same foreground paper clearance as
// D6's surface pattern; it never replaces a contour with punctuation.
fn featureTone(clip:vec4f,owner:vec2u,exact:bool,level:u32,key:u32){
 if(level==0u||clip.w<=0.0||!all(abs(clip)<=vec4f(3.4028234e38))){return;}
 let point=p.rect.xy+(clip.xy/clip.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;
 if(any(point<vec2f(0))||any(point>=vec2f(p.page.xy))){return;}
 let q=at(i32(point.x),i32(point.y));let depth=textureLoad(depthField,q,0).x;if(depth<=0.0){return;}
 let seen=textureLoad(ownerField,q,0).xy;if(exact&&any(seen!=owner)){return;}
 let h=p.worldFromClip*clip;let world=h.xyz/h.w;let surface=d10Unproject(vec2f(q)+vec2f(.5),depth,extent(),p.worldFromClip);
 let width=distance(surface,d10Unproject(vec2f(q)+vec2f(1.5,.5),depth,extent(),p.worldFromClip));if(distance(world,surface)>6.0*width){return;}
 let form=b2Form(seen);if(form==0u||b2Band(form,1u,formRows(form))==0u||protectedPaper(vec2i(floor(point)),form)){return;}
 // The authored density levels retain the native dot/colon/semicolon
 // passages, including the six-point dense ';:' course at level4.
 let entry=array<u32,4>(${2*LADDER_WIDTHS+STEEP.indexOf('.')}u,${2*LADDER_WIDTHS+STEEP.indexOf(':')}u,${2*LADDER_WIDTHS+STEEP.indexOf(';')}u,${2*LADDER_WIDTHS+STEEP.indexOf(';:')}u)[min(level-1u,3u)];
 let word=entry*${1+2*LADDER_GLYPHS}u;var advance=0u;for(var g=0u;g<ladder(word);g++){advance+=ladder(word+2u+2u*g);}
 push(i32(point.y/${ROW}.0),i32(round(point.x-f32(advance)*.5)),0xc0000000u|entry,1u,key);
}
@compute @workgroup_size(64) fn authoredConstruct(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let base=partLabels[0];if(base==0u){return;}let records=base+1u+partLabels[base]*4u;let path=(group.x+group.y*65535u)*64u+lane;
 if(path>=partLabels[records]){return;}
 let start=partLabels[records+1u+path*4u];let end=partLabels[records+2u+path*4u];if(start+1u>=end){return;}let first=linePoint(base+1u+start*4u);
 featureRole=partLabels[records+3u+path*4u];featureN=0u;featureForm=0u;featureRank=abs(first.w);feature=(start*0x9e3779b1u)|1u;featureBase=feature;featureKey=feature<<12u;seq=0u;
 featureArcClaim=0u;curveN=0u;curveValid=end-start<=${CHAIN}u;if(curveValid){for(var i=start;i<end;i++){let point=linePoint(base+1u+i*4u);curvePoint(p.clipFromWorld*vec4f(point.xyz,1.0));}}arcReady=prepareFeatureArc(f32(start),f32(end-1u));if(!arcReady){arcReady=prepareFeatureHook(f32(start),f32(end-1u));}curveReady=!arcReady&&prepareFeatureCurve();
 var previous=p.clipFromWorld*vec4f(first.xyz,1.0);
 for(var i=start+1u;i<end;i++){let point=linePoint(base+1u+i*4u);let current=p.clipFromWorld*vec4f(point.xyz,1.0);featureSegment(previous,current,vec2u(0u),false,i-1u);previous=current;}
 featureFlush();atomicAdd(&status[3],1u);
}
// Tone shares source attachment and visibility, but enters the finite row
// queue only after structural paths. Low-rank fill cannot crowd out a brow,
// opening or contact before the priority sort even sees it.
@compute @workgroup_size(64) fn authoredTone(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let base=partLabels[0];if(base==0u){return;}let records=base+1u+partLabels[base]*4u;let siteIndex=(group.x+group.y*65535u)*64u+lane;
 let toneAt=records+1u+partLabels[records]*4u;if(siteIndex>=partLabels[toneAt]){return;}
 let site=linePoint(toneAt+1u+siteIndex*4u);featureTone(p.clipFromWorld*vec4f(site.xyz,1.0),vec2u(0),false,u32(site.w),(siteIndex*0x9e3779b1u)|1u);
}
fn sourceFeatureClip(features:u32,attached:u32,rigidCount:u32,i:u32,frame:mat4x4f,owner:vec2u)->vec4f{
 if(i<rigidCount){return frame*vec4f(linePoint(features+5u+4u*i).xyz,1.0);}return attachedClip(owner,attached+1u+(i-rigidCount)*8u);
}
fn sourceFeatureRank(features:u32,attached:u32,rigidCount:u32,i:u32)->f32{
 if(i<rigidCount){return linePoint(features+5u+4u*i).w;}return bitcast<f32>(partLabels[attached+4u+(i-rigidCount)*8u]);
}
struct SourceConstructionWork {form:u32,features:u32,attached:u32,rigidCount:u32,count:u32,records:u32,paths:u32,owner:vec2u,frame:mat4x4f}
struct SourcePathWork {range:vec2u,first:vec4f,paper:u32,bounds:vec4i}
var<workgroup> sourceWork:SourceConstructionWork;var<workgroup> sourcePath:SourcePathWork;var<workgroup> sourceCurrent:vec4f;
var<workgroup> openingDepth:array<f32,${CHAIN}>;
fn openingPoint(work:SourceConstructionWork,index:u32)->vec3f{
 let clip=sourceFeatureClip(work.features,work.attached,work.rigidCount,index,work.frame,work.owner);
 return vec3f(p.rect.xy+(clip.xy/clip.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw,clip.z/clip.w);
}
fn openingVertex(work:SourceConstructionWork,path:SourcePathWork,index:u32)->vec3f{
 if(path.paper<=${CHAIN}u){return vec3f(curveQ[index],openingDepth[index]);}
 return openingPoint(work,path.range.x+index);
}
// A2's explicit opening is source-owned paper. Rasterize its complete native
// polygon, not a box inferred from the asset name or from a glyph's advance.
fn prepareOpening(work:SourceConstructionWork,first:u32,end:u32){
 sourcePath.paper=0u;if(end<first+4u){return;}
 var lo=vec2f(3.4028234e38);var hi=-lo;
 for(var i=first;i+1u<end;i++){
  let clip=sourceFeatureClip(work.features,work.attached,work.rigidCount,i,work.frame,work.owner);
  if(clip.w<=0.0||!all(abs(clip)<=vec4f(3.4028234e38))){return;}
  let point=p.rect.xy+(clip.xy/clip.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;
  if(!all(abs(point)<=vec2f(3.4028234e38))){return;}
  lo=min(lo,point);hi=max(hi,point);if(i-first<${CHAIN}u){curveQ[i-first]=point;openingDepth[i-first]=clip.z/clip.w;}
 }
 sourcePath.paper=end-first-1u;
 sourcePath.bounds=vec4i(vec2i(floor(clamp(lo,vec2f(0),vec2f(p.page.xy)))),vec2i(ceil(clamp(hi,vec2f(0),vec2f(p.page.xy)))));
}
fn visibleOpening(work:SourceConstructionWork,xy:vec2i,openingZ:f32)->bool{
 if(openingZ<=0.0||openingZ>1.0){return false;}
 let q=at(xy.x,xy.y);if(any(textureLoad(ownerField,q,0).xy!=work.owner)){return false;}
 let depth=textureLoad(depthField,q,0).x;if(depth<=0.0){return false;}
 let surface=d10Unproject(vec2f(q)+vec2f(.5),depth,extent(),p.worldFromClip);
 let source=d10Unproject(vec2f(q)+vec2f(.5),openingZ,extent(),p.worldFromClip);
 let pixel=distance(surface,d10Unproject(vec2f(q)+vec2f(1.5,.5),depth,extent(),p.worldFromClip));
 return distance(source,surface)<=6.0*pixel;
}
fn protectOpening(work:SourceConstructionWork,path:SourcePathWork,lane:u32){
 if(path.paper<3u){return;}
 let extent=max(vec2i(0),path.bounds.zw-path.bounds.xy);let area=u32(extent.x)*u32(extent.y);
 for(var pixel=lane;pixel<area;pixel+=${FEATURE_LANES}u){
  let xy=path.bounds.xy+vec2i(i32(pixel%u32(extent.x)),i32(pixel/u32(extent.x)));let point=vec2f(xy)+vec2f(.5);var inside=false;
  var previous=openingVertex(work,path,path.paper-1u).xy;
  for(var i=0u;i<path.paper;i++){
   let current=openingVertex(work,path,i).xy;
   if((previous.y>point.y)!=(current.y>point.y)){
    let crossing=previous.x+(point.y-previous.y)*(current.x-previous.x)/(current.y-previous.y);if(point.x<crossing){inside=!inside;}
   }
   previous=current;
  }
  if(!inside){continue;}let a=openingVertex(work,path,0u);
  // Perspective depth is linear in screen barycentrics. Test the opening's
  // actual carrier triangles, so a hidden far window cannot erase its near body.
  for(var i=1u;i+1u<path.paper;i++){
   let b=openingVertex(work,path,i);let c=openingVertex(work,path,i+1u);let u=b.xy-a.xy;let v=c.xy-a.xy;let w=point-a.xy;let area=u.x*v.y-u.y*v.x;
   if(abs(area)<1e-6){continue;}let beta=(w.x*v.y-w.y*v.x)/area;let gamma=(u.x*w.y-u.y*w.x)/area;let alpha=1.0-beta-gamma;
   if(min(alpha,min(beta,gamma))<-.001){continue;}
   if(visibleOpening(work,xy,alpha*a.z+beta*b.z+gamma*c.z)){
    atomicOr(&forms[${FEATURE_PIXELS_AT}u+p.page.x*p.page.y+u32(xy.y)*p.page.x+u32(xy.x)],2u|(work.form<<16u));break;
   }
  }
 }
}
fn sourceConstructionWork(form:u32,firstPath:u32)->SourceConstructionWork{
 var work:SourceConstructionWork;if(form==0u||atomicLoad(&forms[${POSES_AT}u])!=0u){return work;}
 let source=netSource(form);if(source==${NONE}){return work;}let faces=partLabels[source];let joints=partLabels[source+4u+2u*faces];let features=source+5u+select(2u,5u,joints>0u)*faces+8u*joints;
 let rigidCount=partLabels[features];let attached=features+select(1u,5u+4u*rigidCount,rigidCount>0u);let count=rigidCount+partLabels[attached];
 let records=attached+1u+8u*partLabels[attached];let paths=partLabels[records];if(firstPath>=paths){return work;}
 let owner=vec2u(atomicLoad(&b2Held[${B2_FORMS*4}u+form*2u]),atomicLoad(&b2Held[${B2_FORMS*4}u+form*2u+1u]))-vec2u(1u);
 var frame=mat4x4f();if(rigidCount>0u){let c0=sourceClip(owner,partLabels[features+1u]);let c1=sourceClip(owner,partLabels[features+2u]);let c2=sourceClip(owner,partLabels[features+3u]);let c3=sourceClip(owner,partLabels[features+4u]);if(c0.w==0.0||c1.w==0.0||c2.w==0.0||c3.w==0.0){return work;}frame=mat4x4f(c1-c0,c2-c0,c3-c0,c0);}
 return SourceConstructionWork(form,features,attached,rigidCount,count,records,paths,owner,frame);
}
@compute @workgroup_size(${FEATURE_LANES}) fn sourceConstruct(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 if(lane==0u){sourceWork=sourceConstructionWork(atomicLoad(&forms[${FEATURE_QUEUE_AT+3}u+group.x]),group.y);}
 let work=workgroupUniformLoad(&sourceWork);if(work.form==0u){return;}
 for(var path=group.y;path<work.paths;path+=65535u){
  if(lane==0u){
   sourcePath.range=vec2u(0u);sourcePath.paper=0u;let record=work.records+1u+8u*path;let i=partLabels[record];let end=i+partLabels[record+1u];
   if(end<=work.count&&end>i+1u){
    sourcePath.range=vec2u(i,end);let rank=sourceFeatureRank(work.features,work.attached,work.rigidCount,i);
    featureRole=partLabels[record+5u];featureN=0u;featureForm=work.form;featureRank=abs(rank);feature=(work.form*0x9e3779b1u+partLabels[record+2u]*0x85ebca77u)|1u;featureBase=feature;featureKey=feature<<12u;seq=0u;
    featureArcClaim=0u;curveN=0u;curveValid=end-i>2u&&end-i<=${CHAIN}u;if(curveValid){for(var j=i;j<end;j++){curvePoint(sourceFeatureClip(work.features,work.attached,work.rigidCount,j,work.frame,work.owner));}}arcReady=prepareFeatureArc(f32(i),f32(end-1u));if(!arcReady){arcReady=prepareFeatureHook(f32(i),f32(end-1u));}curveReady=!arcReady&&prepareFeatureCurve();
    sourcePath.first=sourceFeatureClip(work.features,work.attached,work.rigidCount,i,work.frame,work.owner);
    if((partLabels[record+6u]&1u)!=0u){prepareOpening(work,i,end);}
   }
  }
  // This packet is not overwritten until the path-end barrier. Empty
  // records need their own post-read rendezvous before the next packet.
  let pathWork=workgroupUniformLoad(&sourcePath);let range=pathWork.range;if(range.y<=range.x+1u){workgroupBarrier();continue;}var previous=pathWork.first;
  if(pathWork.paper>0u){protectOpening(work,pathWork,lane);workgroupBarrier();}
  for(var j=range.x+1u;j<range.y;j++){
   if(lane==0u){sourceCurrent=sourceFeatureClip(work.features,work.attached,work.rigidCount,j,work.frame,work.owner);}
   let current=workgroupUniformLoad(&sourceCurrent);cooperativeFeatureSegment(previous,current,work.owner,j-1u,lane);previous=current;
  }
  if(lane==0u){featureFlush();atomicAdd(&status[3],1u);}workgroupBarrier();
 }
}

@compute @workgroup_size(${FEATURE_LANES}) fn sourceTone(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let form=atomicLoad(&forms[${FEATURE_QUEUE_AT+3}u+group.x]);if(form==0u||atomicLoad(&forms[${POSES_AT}u])!=0u){return;}
 let source=netSource(form);if(source==${NONE}){return;}let faces=partLabels[source];let joints=partLabels[source+4u+2u*faces];let features=source+5u+select(2u,5u,joints>0u)*faces+8u*joints;
 let rigidCount=partLabels[features];let attached=features+select(1u,5u+4u*rigidCount,rigidCount>0u);let count=rigidCount+partLabels[attached];
 let records=attached+1u+8u*partLabels[attached];let toneAt=records+1u+partLabels[records]*8u;
 if(group.y*${FEATURE_LANES}u+lane>=partLabels[toneAt]){return;}
 let owner=vec2u(atomicLoad(&b2Held[${B2_FORMS*4}u+form*2u]),atomicLoad(&b2Held[${B2_FORMS*4}u+form*2u+1u]))-vec2u(1u);
 var frame=mat4x4f();if(rigidCount>0u){let c0=sourceClip(owner,partLabels[features+1u]);let c1=sourceClip(owner,partLabels[features+2u]);let c2=sourceClip(owner,partLabels[features+3u]);let c3=sourceClip(owner,partLabels[features+4u]);if(c0.w==0.0||c1.w==0.0||c2.w==0.0||c3.w==0.0){return;}frame=mat4x4f(c1-c0,c2-c0,c3-c0,c0);}
 for(var tone=group.y*${FEATURE_LANES}u+lane;tone<partLabels[toneAt];tone+=${65535*FEATURE_LANES}u){let site=partLabels[toneAt+1u+tone*2u];let level=partLabels[toneAt+2u+tone*2u];
  featureTone(sourceFeatureClip(features,attached,rigidCount,site,frame,owner),owner,true,level,(form*0x9e3779b1u+tone*0x85ebca77u)|1u);
 }
}

// The part word of the face under q (mesh-part-graph: 1 limb, 2 fork, 4 root, 8 cap, chain + 1 from bit 8); 0 without one.
fn partAt(q:vec2i)->u32{let b=block(textureLoad(ownerField,q,0).xy);let f=textureLoad(faceField,q,0).x;if(b==${NONE}||f>=0xfffffffeu){return 0u;}return partLabels[b+4u+2u*(f&0x0fffffffu)];}
// A6 rounds: A2's round class uses ONE library template by A3's projected HEIGHT in rows
// (not width and not a visible fragment). A template glyph over a nearer form is occluded.
@compute @workgroup_size(64) fn roundForms(@builtin(global_invocation_id) id:vec3u){
 let form=id.x+1u;if(form>=65521u){return;}let f=form*8u;let seen=atomicLoad(&forms[f+4u]);
 if((seen&1536u)==0u){return;}
 let bound=sourceBound(form);if(bound.state!=1u){return;}let lo=bound.extent.xy;let hi=bound.extent.zw;
 let size=hi-lo;let projectedRows=size.y/${ROW}.0;var rows=i32(round(projectedRows));
 // D9: a box (A2: six flat patches, twelve faces) within a row and a half each way is ONE whole glyph, its outline
 // (a5-vocabulary STEEP's square). One under a glyph across (a sliver showing behind its stack) joins its neighbours: no line of its own.
 if((seen&1024u)!=0u&&max(size.x,size.y)<=${ROW*1.5}){
  if(min(size.x,size.y)<5.0){return;}let entry=${2*LADDER_WIDTHS+STEEP.indexOf('□')}u;let mid=(lo+hi)*.5;
  if(push(i32(mid.y/${ROW}.0),i32(round(mid.x-f32(ladder(entry*${1+2*LADDER_GLYPHS}u+2u))*.5)),0x40000000u|entry|(1u<<18u),49152u,form<<12u)){atomicOr(&forms[f+4u],256u);}return;
 }
 if((seen&512u)==0u){return;}
 // Small discs take one retained whole round. Oblique slivers and larger
 // detailed parts retain the native feature network and authored paths.
 if((seen&4096u)!=0u&&(rows>6||size.x<.65*size.y||size.x>1.5*size.y||lo.x<1.0||hi.x>=f32(p.page.x))){return;}
 // D9: a disc below the two-row construction is one closed native
 // round, never independent rim fragments. Its return is anchored to the
 // source's foot, as a tiny box uses one whole square at this scale.
 if((seen&4096u)!=0u&&projectedRows<${firstRows}.0&&min(size.x,size.y)>=4.0&&size.x>=.65*size.y&&size.x<=1.5*size.y&&lo.x>=1.0&&hi.x<f32(p.page.x)){
  let entry=${2*LADDER_WIDTHS+STEEP.indexOf('o')}u;let advance=ladder(entry*${1+2*LADDER_GLYPHS}u+2u);
  let row=i32(round((hi.y-13.0)/${ROW}.0));let pen=i32(round((lo.x+hi.x-f32(advance))*.5));
  let q=at(pen+i32(advance)/2,row*${ROW}+10);let owner=textureLoad(ownerField,q,0).xy;let near=bitcast<f32>(atomicLoad(&forms[f+5u]));
  if(row>=0&&row*${ROW}+13<i32(p.page.y)&&((owner.x|owner.y)==0u||b2Form(owner)==form||textureLoad(depthField,q,0).x<=near)){
   if(push(row,pen,0x40000000u|entry|(1u<<18u),99001u,form<<12u)){atomicOr(&forms[f+4u],256u);return;}
  }
 }
 // B6: a round keeps its template size and its top row while it is within three quarters of a row of them.
 let sized=((form*0x9e3779b1u)^0x51ed270bu)|1u;let held=b6Held(sized);var targetTop=lo.y/${ROW}.0;
 if((seen&4096u)!=0u&&rows>=${firstRows}&&rows<=${lastRows}){let h=1u+u32(rows-${firstRows})*4u;targetTop=(hi.y-f32(rounds(h+3u)))/${ROW}.0;}var top=i32(round(targetTop));
 var heldTop=lo.y/${ROW}.0;let heldRows=i32(held&255u);
 if((seen&4096u)!=0u&&heldRows>=${firstRows}&&heldRows<=${lastRows}){heldTop=(hi.y-f32(rounds(1u+u32(heldRows-${firstRows})*4u+3u)))/${ROW}.0;}
 if(held!=${NONE}&&abs(projectedRows-f32(heldRows))<.75&&abs(heldTop-f32(held>>8u))<.75){rows=heldRows;top=i32(held>>8u);}
 else{b6Keep(sized,u32(clamp(rows,0,255))|(u32(max(top,0))<<8u));}
 if(rows<${firstRows}||rows>${lastRows}||lo.y<1.0||hi.y>=f32(p.page.y)){return;}
 var emitted=0u;
 let h=1u+u32(rows-${firstRows})*4u;let mid=i32(round((lo.x+hi.x)*.5));
 let near=bitcast<f32>(atomicLoad(&forms[f+5u]));
 // At the small disc tier the connected outline carries the part's read.
 // Incidental mesh and source-detail runs cannot erase it at row admission.
 let rank=select(min(96000u,u32(3.0*3.1415927*size.y*16.0)),99001u,(seen&4096u)!=0u);
 for(var g=rounds(h+1u);g<rounds(h+1u)+rounds(h+2u);g++){
  let a=1u+rounds(0u)*4u+g*4u;let row=top+i32(rounds(a+1u));let pen=mid+bitcast<i32>(rounds(a));
  let q=at(pen+i32(rounds(a+3u))/2,row*${ROW}+8);let o=textureLoad(ownerField,q,0).xy;
  if((o.x|o.y)!=0u&&b2Form(o)!=form&&textureLoad(depthField,q,0).x>near){continue;}
  if(push(row,pen,0x80000000u|g,rank,(form<<12u)|(g&4095u))){emitted++;}
 }
 if(emitted>0u){atomicOr(&forms[f+4u],256u);}
}
// A2 plane regions with shared edges, posed (agreed design: Selection, then Articulation anchors first). The part graph compiles
// each source's FEATURE NETWORK once: junctions (vertices where the shared edges and borders of its smooth patches meet and turn)
// and the straight paths between them. B1: a junction is posed where the field shows it: the pixel of a face that lies nearest
// that corner (the corner's weight in the field, .9 or more). Per (form, junction) slot: [key, corner confidence OR native f32 x, row line,
// placed line, placed x, column-major corner address OR native f32 y with bit31 set]. Native coordinates
// keep the whole page and full subpixel precision; legacy corners stay intact.
fn netSlot(form:u32,j:u32,claim:bool)->u32{
 let key=((form<<16u)|j)+1u;var s=(key*0x9e3779b1u)>>15u;
 for(var i=0u;i<16u;i++){
  let slot=${FORM_WORDS}u+s*${NET_WORDS}u;let old=atomicLoad(&forms[slot]);if(old==key){return slot;}
  if(old==0u){if(!claim){return 0u;}loop{let r=atomicCompareExchangeWeak(&forms[slot],0u,key);if(r.exchanged||r.old_value==key){return slot;}if(r.old_value!=0u){break;}}}
  s=(s+1u)&${NET-1}u;
 }
 return 0u;
}
// The surface under a page pixel: (form, its smooth patch); form 0 where there is none.
fn faceAt(x:i32,y:i32)->vec2u{
 if(x<0||y<0||u32(x)>=p.page.x||u32(y)>=p.page.y){return vec2u(0u);}
 let q=at(x,y);let o=textureLoad(ownerField,q,0).xy;if((o.x|o.y)==0u||textureLoad(depthField,q,0).x<=0.0){return vec2u(0u);}
 return vec2u(b2Form(o),d10Patch(q,o));
}
// Exact incumbent corner winner: greatest quantized barycentric weight,
// then greatest x, then y. Two bounded passes keep this ordering without
// squeezing full-page coordinates into the old 11-bit fields.
fn poseCorners(id:vec3u,place:bool){
 if(id.x>=p.page.x||id.y>=p.page.y){return;}
 let q=at(i32(id.x),i32(id.y));let o=textureLoad(ownerField,q,0).xy;let b=block(o);let f=textureLoad(faceField,q,0).x;
 if(b==${NONE}||f>=0xfffffffeu||textureLoad(depthField,q,0).x<=0.0){return;}
 let faces=partLabels[b];let face=f&0x0fffffffu;if(face>=faces||partLabels[b+4u+2u*faces]==0u){return;}
 let c=textureLoad(cornerField,q,0).xy;let w=vec3f(c,1.0-c.x-c.y);
 for(var i=0u;i<3u;i++){
  if(!(w[i]>=.9)){continue;}let j=partLabels[b+5u+2u*faces+3u*face+i];if(j==0u){continue;}
  let quality=u32(min(w[i],1.0)*1023.0);
  if(!place&&atomicLoad(&forms[${POSES_AT}u])==0u){
   let native=sourceClip(o,j);
   if(native.w>0.0&&all(abs(native)<=vec4f(3.4028234e38))){
    let point=p.rect.xy+(native.xy/native.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;
    if(all(abs(point)<=vec2f(3.4028234e38))&&all(point>=vec2f(0))&&all(point<vec2f(p.page.xy))){continue;}
   }
  }
  let slot=netSlot(b2Form(o),j-1u,!place);if(slot==0u){continue;}
  if(place){if(atomicLoad(&forms[slot+1u])==quality){atomicMax(&forms[slot+5u],id.x*p.page.y+id.y+1u);}}
  else{atomicMax(&forms[slot+1u],quality);}
 }
}
@compute @workgroup_size(16,16) fn posed(@builtin(global_invocation_id) id:vec3u){poseCorners(id,false);}
@compute @workgroup_size(16,16) fn placeCorners(@builtin(global_invocation_id) id:vec3u){poseCorners(id,true);}
// A posed junction: (x, y, weight).
${sourcePoseReader(POSES_AT,B2_FORMS*4,B2_FORMS)}
fn netRaw(slot:u32)->vec3f{
 let w=atomicLoad(&forms[slot+1u]);let nativeY=atomicLoad(&forms[slot+5u]);
 if((nativeY&0x80000000u)!=0u){return vec3f(bitcast<f32>(w),bitcast<f32>(nativeY&0x7fffffffu),1.0);}
 if(nativeY==0u){return vec3f(0);}
 let sample=nativeY-1u;return vec3f(f32(sample/p.page.y)+.5,f32(sample%p.page.y)+.5,f32(w)/1023.0);
}
// The junction over a path's end e (junction + 1) when that path runs near level from p (10 px or less apart in y, twice that in x); 0 otherwise.
fn netLevel(form:u32,e:u32,p:vec3f)->u32{
 if(e==0u){return 0u;}let s=netSlot(form,e-1u,false);if(s==0u){return 0u;}let q=netRaw(s);
 return select(0u,s,q.z>=.9&&abs(q.y-p.y)<=10.0&&abs(q.x-p.x)>=2.0*abs(q.y-p.y));
}
// Practitioner rule: a form's horizontals land on rows. Junctions joined by a near-level path share ONE row line, that of the lowest
// junction among them within two paths: the row line nearest it, held while it stays within 11 px of that line (B6). So a box face's
// top is one course and its foot another, whatever perspective tilts them. Computed once per junction per frame (netRows).
// The part-graph block of a form's source (NONE without one).
fn netSource(form:u32)->u32{return block(vec2u(atomicLoad(&b2Held[${B2_FORMS*4}u+form*2u]),atomicLoad(&b2Held[${B2_FORMS*4}u+form*2u+1u]))-vec2u(1u));}
@compute @workgroup_size(64) fn netRows(@builtin(global_invocation_id) id:vec3u){
 let slot=${FORM_WORDS}u+id.x*${NET_WORDS}u;if(id.x>=${NET}u||atomicLoad(&forms[slot])==0u){return;}
 let key=atomicLoad(&forms[slot])-1u;let form=key>>16u;let source=netSource(form);if(source==${NONE}){return;}
 let me=netRaw(slot);var lead=slot;var low=key&0xffffu;let paths=source+5u+5u*partLabels[source];
 for(var a=0u;a<6u;a++){
  let e=partLabels[paths+8u*(key&0xffffu)+1u+a];let s1=netLevel(form,e,me);if(s1==0u){continue;}
  if(e-1u<low){low=e-1u;lead=s1;}
  for(var b=0u;b<6u;b++){let f=partLabels[paths+8u*(e-1u)+1u+b];if(f==0u||f-1u>=low){continue;}let s2=netLevel(form,f,netRaw(s1));if(s2!=0u){low=f-1u;lead=s2;}}
 }
 let y=netRaw(lead).y;let hold=(atomicLoad(&forms[lead])*0x85ebca77u)|1u;let was=b6Held(hold);
 var line=round(y/${ROW}.0)*${ROW}.0;if(was!=${NONE}&&abs(y-bitcast<f32>(was))<=11.0){line=bitcast<f32>(was);}else{b6Keep(hold,bitcast<u32>(line));}
 atomicStore(&forms[slot+2u],bitcast<u32>(line));
}
// A junction and its row line: (x, y, line, weight).
fn netRow(slot:u32)->vec4f{let me=netRaw(slot);return vec4f(me.xy,bitcast<f32>(atomicLoad(&forms[slot+2u])),me.z);}
// A face a row and a quarter tall keeps two rows: a junction whose upright path rises 21 px or more to a junction whose line is
// under two rows above its own takes the line two rows under that one (the head course and the foot course each need a row).
// Practitioner rule: a straight part is one unit moved a fixed number of px per row (upright 0, half diagonal 8, full diagonal 16).
// A junction whose path falls to a junction on a lower row line, leaning 3 to 48 px per row, is depicted at that junction's x plus 8
// (a lean to 11) or 16 px per row between the lines: the course that starts here meets the diagonal (a box top is a parallelogram).
@compute @workgroup_size(64) fn netPlace(@builtin(global_invocation_id) id:vec3u){
 let slot=${FORM_WORDS}u+id.x*${NET_WORDS}u;if(id.x>=${NET}u||atomicLoad(&forms[slot])==0u){return;}
 let key=atomicLoad(&forms[slot])-1u;let source=netSource(key>>16u);if(source==${NONE}){return;}
 var me=netRow(slot);let paths=source+5u+5u*partLabels[source]+8u*(key&0xffffu);var leaned=false;
 for(var a=0u;a<6u;a++){
  let e=partLabels[paths+1u+a];if(e==0u){continue;}let s=netSlot(key>>16u,e-1u,false);if(s==0u){continue;}let q=netRow(s);if(q.w<.9){continue;}
  if(me.y-q.y>=21.0&&abs(q.x-me.x)<=.5*(me.y-q.y)&&me.z-q.z<${2*ROW}.0){me.z=q.z+${2*ROW}.0;}
  let between=(q.z-me.z)/${ROW}.0;let lean=(me.x-q.x)/max(between,1.0);
  if(!leaned&&between>=1.0&&abs(lean)>3.0&&abs(lean)<=48.0){me.x=q.x+sign(lean)*select(8.0,16.0,abs(lean)>11.0)*between;leaned=true;}
 }
 atomicStore(&forms[slot+3u],bitcast<u32>(me.z));atomicStore(&forms[slot+4u],bitcast<u32>(me.x));
}
// A posed junction as it is drawn: (placed x, y, placed line, weight).
fn netAt(slot:u32)->vec4f{let me=netRaw(slot);return vec4f(bitcast<f32>(atomicLoad(&forms[slot+4u])),me.y,bitcast<f32>(atomicLoad(&forms[slot+3u])),me.z);}
// Each path of the network, from its lower junction: ONE construction part between the two posed junctions, replacing the line pixels
// it covers. The path is tested every 8 px: a stretch is visible where the form lies 2 px to one side or both: two patches of the form
// (a crease) or, on one side, paper or a form that is not in front (an outline). D1(c): a path partly hidden by a nearer form draws
// its visible stretches. Beside a face under 10 px across the crease is the form's outline and that face's own outline is not drawn.
// Off a box an interior path draws by the tracer's rank rule. A level path is the course on its row line; an upright or steep one
// takes the flank record of its lean in every row between its two row lines (D5: upright in the world, upright on the page).
@compute @workgroup_size(64) fn network(@builtin(global_invocation_id) id:vec3u){
 let slot=${FORM_WORDS}u+id.x*${NET_WORDS}u;if(id.x>=${NET}u){return;}let key=atomicLoad(&forms[slot]);if(key==0u){return;}
 let form=(key-1u)>>16u;let j=(key-1u)&0xffffu;let flags=atomicLoad(&forms[form*8u+4u]);if(netRaw(slot).z<.9||((flags&256u)!=0u&&(flags&4096u)==0u)||((flags&512u)!=0u&&(flags&4096u)==0u)){return;}
 let source=netSource(form);if(source==${NONE}){return;}let pa=netAt(slot);let rows=formRows(form);let paths=source+5u+5u*partLabels[source]+8u*j;
 for(var path=0u;path<6u;path++){
  let end=partLabels[paths+1u+path];if(end==0u||end-1u<=j){continue;}
  let other=netSlot(form,end-1u,false);if(other==0u||netRaw(other).z<.9){continue;}let pb=netAt(other);
  let ta=pa.xy;let tb=pb.xy;let span=distance(ta,tb);if(span<8.0){continue;}let dir=(tb-ta)/span;let nrm=vec2f(dir.y,-dir.x);
  let tests=u32(clamp(span/8.0,3.0,64.0));var seen=vec2u(0u);var crease=0u;var outline=0u;var thin=0u;var edge=0;var grouped=0u;
  for(var k=0u;k<tests;k++){
   let s=mix(ta,tb,(f32(k)+.5)/f32(tests));let lp=vec2i(s+2.0*nrm);let rp=vec2i(s-2.0*nrm);let l=faceAt(lp.x,lp.y);let r=faceAt(rp.x,rp.y);
   if(l.x!=form&&r.x!=form){let center=faceAt(i32(s.x),i32(s.y));if(center.x==form){outline++;thin++;seen[k/32u]|=1u<<(k%32u);edge++;}continue;}
   if(l.x==form&&r.x==form){if(l.y!=r.y){crease++;seen[k/32u]|=1u<<(k%32u);}continue;}
   let far=select(l,r,l.x==form);let fp=select(lp,rp,l.x==form);let np=select(rp,lp,l.x==form);
   // A source boundary between coplanar neighbouring surfaces is not an
   // outline. Apply the same geometric contact rule as D10, including tiles.
   if(far.x!=0u){let nearSurface=d10At(at(np.x,np.y),extent(),p.worldFromClip);let farSurface=d10At(at(fp.x,fp.y),extent(),p.worldFromClip);
    if(nearSurface.on&&farSurface.on&&dot(nearSurface.n,farSurface.n)>.995){let a=d10Unproject(vec2f(at(np.x,np.y))+vec2f(.5),nearSurface.d,extent(),p.worldFromClip);let b=d10Unproject(vec2f(at(fp.x,fp.y))+vec2f(.5),farSurface.d,extent(),p.worldFromClip);if(abs(dot(a-b,nearSurface.n))<.001*max(1.0,distance(a,b))){continue;}}}
   let d=textureLoad(depthField,at(fp.x,fp.y),0).x;let e=textureLoad(depthField,at(np.x,np.y),0).x;
   if(far.x==0u||d<=e*1.03){outline++;seen[k/32u]|=1u<<(k%32u);edge+=select(1,-1,l.x==form);if(far.x!=0u&&d>=.75*e&&small(form)&&small(far.x)){grouped++;}}
  }
  let live=crease+outline;let fold=crease>outline;if(live<3u||live*4u<tests||(!fold&&thin==0u&&u32(abs(edge))*2u<outline)){continue;}
  // The side the page beyond the form lies on (an outline), and how far the path's own line pixels reach on that side.
  var out=nrm*f32(sign(edge));var weight=select(3u,2u,fold||grouped*2u>live);var reach=3;let mid=(ta+tb)*.5;
  if(fold){
   let lf=faceAt(i32(mid.x+10.0*nrm.x),i32(mid.y+10.0*nrm.y)).x==form;let rf=faceAt(i32(mid.x-10.0*nrm.x),i32(mid.y-10.0*nrm.y)).x==form;
   if(!lf||!rf){weight=3u;reach=16;out=select(-nrm,nrm,!lf);}
  }else{
   let deep=faceAt(i32(mid.x-10.0*out.x),i32(mid.y-10.0*out.y));let near=faceAt(i32(mid.x-2.0*out.x),i32(mid.y-2.0*out.y));
   if(thin==0u&&deep.x==form&&deep.y!=near.y){continue;}
  }
  let inside=select(-out,nrm,fold&&reach==3);
  let a=vec2f(pa.x,pa.z);let b=vec2f(pb.x,pb.z);let len=distance(a,b);if(len<8.0||(weight==2u&&b2Band(form,1u,rows)==0u)){continue;}
  // Between two row lines a path is one flank glyph per row unless it leans over two glyph widths a row (then the ladder run).
  var steep=a.y!=b.y&&abs(b.x-a.x)*${ROW}.0<=34.0*abs(b.y-a.y);let c=mid+3.0*inside;
  let wa=spot(mix(ta,tb,.15)+2.0*inside);let wb=spot(mix(ta,tb,.85)+2.0*inside);let up=wa.w*wb.w>0.0&&abs(normalize(wb.xyz-wa.xyz+vec3f(1e-9)).y)>.985;
  if(up&&a.y!=b.y){steep=true;}
  let rank=rankOf(weight,i32(span),i32(mid.x),i32(mid.y),steep);feature=form;seq=0u;nativeForm=form;nativeDirection=directionBin(dir);nativeCrease=weight==2u&&outline==0u;let tie=(u32(mid.y)*p.page.x+u32(mid.x))<<12u;
  if(weight==2u&&((flags&1024u)==0u||!fold)&&rank<select(1u,2u,b2Band(form,1u,rows)<2u)*32u*u32(min(select(40.0,30.0,steep),rows*${ROW/4}))){continue;}
  // A proposal has not survived native row admission yet. Preserve the
  // complete tracing producer; clearing it here lost the edge whenever the
  // proposed course was too short or later lost a pen collision. Final row
  // priority and committed source coverage decide the visible strokes.
  atomicAdd(&status[3],1u);
  if(!steep){
   let role=select(select(select(2u,0u,out.y<-.5),3u,out.y>.5),1u,weight==2u);let band=b2Band(form,role,rows);
   // A level course lies on its row line between the uprights at its ends. Only an outline's foot (the page beyond it lies below) is
   // the foot of the row above the line; every other course is the head of the row below it, so a top face one row tall keeps its
   // back course and its front course in two rows. The record is read at the phase that spells that head or foot (A5: the cap word
   // at phase 2, in the smallest band the flank word; any word at phase 12). One run per visible stretch.
   let level=a.y==b.y;let foot=role==3u;
   let kind=select(role,select(select(0u,2u,band==0u),3u,foot),level)|(band<<2u)|(weight<<4u);
   let side=vec2f(0.0,select(0.0,select(2.5,-4.5,foot),level));var start=-1;
   for(var k=0u;k<=tests;k++){
    let on=k<tests&&(seen[k/32u]&(1u<<(k%32u)))!=0u;if(on&&start<0){start=i32(k);}
    if(on||start<0){continue;}
    var head=mix(a,b,f32(start)/f32(tests))+side;var tail=mix(a,b,f32(k)/f32(tests))+side;start=-1;
    if(head.x>tail.x){let t=head;head=tail;tail=t;}
    if(a.y==b.y){head.x+=3.0;tail.x-=3.0;}
    if(tail.x-head.x>=4.0||abs(tail.y-head.y)>=4.0){run(head,tail,kind,rank,tie);}
   }
   continue;
  }
  let top=select(a,b,a.y>b.y);let low=select(b,a,a.y>b.y);
  let part=select(1u,2u,weight==3u);let slope=(low.x-top.x)/(low.y-top.y);var lean=slope*${ROW}.0;
  // B6: the path's held lean, keyed by the feature (form, its two junctions).
  let hold=((key*0x9e3779b1u)^(end*0x85ebca77u))|1u;let old=b6Held(hold);if(old!=${NONE}&&abs(bitcast<f32>(old)-lean)<=2.0){lean=bitcast<f32>(old);}else{b6Keep(hold,bitcast<u32>(lean));}
  let g=record(part|(max(b2Band(form,part,rows),1u)<<2u),vec2f(select(clamp(lean,-${ROW}.0,${ROW}.0),0.0,abs(lean)<=3.0||up),${ROW}.0),8u);
  for(var row=i32(round(top.y/${ROW}.0));row<i32(round(low.y/${ROW}.0));row++){
   let y=f32(row*${ROW})+8.5;let t=u32(clamp((y-a.y)/(b.y-a.y),0.0,.999)*f32(tests));if((seen[t/32u]&(1u<<(t%32u)))==0u){continue;}
   put(row,i32(round(top.x+(y-top.y)*slope))+bitcast<i32>(table[g+8u]),(table[g]-1u)|(table[g+1u]<<18u),rank,tie);
  }
 }
}
// Anchors first, before any path is traced. From the A2 part graph: the apex of a chain's free end pointing up the page (a cap
// face's pixel with none of its chain above it or left of it in its row and no nearer surface over it; not a box or a
// whole round) takes ONE cap glyph by the end's width 6 px below: an arch to 12 px, an arc to 28. It outranks every run.
// A rounded end only: both its sides in one smooth patch (not a gable or a rock), five eighths as wide 3 px below (not a point).
fn chainAt(x:i32,y:i32)->u32{if(x<0||y<0||u32(x)>=p.page.x||u32(y)>=p.page.y){return 0u;}return partAt(at(x,y))>>8u;}
@compute @workgroup_size(16,16) fn anchors(@builtin(global_invocation_id) id:vec3u){
 if(id.x>=p.page.x||id.y>=p.page.y){return;}
 let x=i32(id.x);let y=i32(id.y);let q=at(x,y);let own=textureLoad(ownerField,q,0).xy;let d=textureLoad(depthField,q,0).x;
 let part=partAt(q);let chain=part>>8u;if(chain==0u){return;}
 // A foot: the lowest pixel of a chain's root region (PART_ROOT: the end that stands on its source's support plane) takes ONE
 // return_base word of the grammar under it, as wide as the end 6 px above and a glyph to each side.
 if((part&4u)!=0u){
  var low=true;for(var dx=-14;dx<=14;dx++){if(dx<0&&chainAt(x+dx,y)==chain){low=false;}for(var dy=1;dy<=3;dy++){if(chainAt(x+dx,y+dy)==chain){low=false;}}}
  var lo=31;var hi=-31;for(var dx=-30;dx<=30;dx++){if(chainAt(x+dx,y-6)==chain){lo=min(lo,dx);hi=dx;}}
  if(low&&hi-lo>=4){
   let form=b2Form(own);let r=record(3u|(b2Band(form,3u,formRows(form))<<2u),vec2f(1.0,0.0),u32(y%${ROW}));
   push(y/${ROW}+bitcast<i32>(table[r+3u]),x+lo-8,(table[r]-1u)|(((u32(hi-lo+16)/max(table[r+2u],1u)+1u)*table[r+1u])<<18u),100000u,id.y*p.page.x+id.x);
  }
 }
 if((part&8u)==0u){return;}
 for(var dx=-14;dx<=14;dx++){if(dx<0&&chainAt(x+dx,y)==chain){return;}for(var dy=1;dy<=3;dy++){if(chainAt(x+dx,y-dy)==chain){return;}}}
 if(textureLoad(depthField,at(x,y-2),0).x>textureLoad(depthField,q,0).x){return;}
 let o=textureLoad(ownerField,q,0).xy;if((atomicLoad(&forms[b2Form(o)*8u+4u])&1280u)!=0u){return;}
 var lo=31;var hi=-31;var near=0;for(var dx=-30;dx<=30;dx++){if(chainAt(x+dx,y+6)==chain){lo=min(lo,dx);hi=dx;}if(chainAt(x+dx,y+3)==chain){near++;}}
 if(hi-lo<4||hi-lo>27||near*8<(hi-lo)*5||d10Patch(at(x+lo,y+6),o)!=d10Patch(at(x+hi,y+6),o)){return;}let narrow=hi-lo<12;let cap=${2*LADDER_WIDTHS}u+select(${STEEP.indexOf('⌒')}u,${STEEP.indexOf('∩')}u,narrow);
 push((y+6)/${ROW},x+(lo+hi)/2-select(7,8,narrow),0x40000000u|cap|(1u<<18u),100000u,id.y*p.page.x+id.x);
}
fn lineAt(x:i32,y:i32)->u32{if(x<0||y<0||u32(x)>=p.page.x||u32(y)>=p.page.y){return 0u;}return lines[u32(y)*p.page.x+u32(x)];}
// A steep line pixel at (v, c) on scanline c; or a shallow one at (c, v) in column c.
fn on(steep:bool,c:i32,v:i32)->bool{let w=lineAt(select(c,v,steep),select(v,c,steep));return w!=0u&&((w&128u)!=0u)==steep;}
// The line's span on scanline (or column) c touching [a-1, b+1]: (first, last); first > last where the line ends.
fn span(steep:bool,c:i32,a:i32,b:i32)->vec2i{
 var v=a-1;
 loop{if(v>b+1){return vec2i(1,0);}if(on(steep,c,v)){break;}v++;}
 var lo=v;var hi=v;
 for(var k=0;k<8&&on(steep,c,lo-1);k++){lo--;}
 for(var k=0;k<8&&on(steep,c,hi+1);k++){hi++;}
 return vec2i(lo,hi);
}
// Selection rank of a line (D10): class weight x projected length (to 1000 px) x contrast (the lit value's step across the
// line at its head, 1 to 4). An anchor (100000) outranks every line.
fn rankOf(weight:u32,len:i32,x:i32,y:i32,steep:bool)->u32{
 let o=select(vec2i(0,4),vec2i(4,0),steep);let l=vec3f(.2126,.7152,.0722);
 let a=max(0.0,dot(textureLoad(colorField,at(x+o.x,y+o.y),0).rgb,l));let b=max(0.0,dot(textureLoad(colorField,at(x-o.x,y-o.y),0).rgb,l));
 var contrast=0.0;if(all(abs(vec2f(a,b))<=vec2f(3.4028234e38))){contrast=clamp(abs(a-b)/max(max(a,b),1e-3),0.0,1.0);}
 // HDR/procedural radiance may be negative or nonfinite. Native lines
 // always remain below the identity passages admitted before them.
 return min(weight,3u)*u32(clamp(len,0,1000))*u32(1.0+3.0*contrast)*8u;
}
// Path tracer: the pixel that starts a line (a steep line's first scanline, a shallow line's first column) walks its
// whole feature path, across text rows, and draws it.
// The queue contains EVERY nonzero oriented pixel, before network removes
// pixels it replaces. Empty-page invocations need no private path arrays.
// Large pages that cannot hold the queue retain the complete linear domain.
@compute @workgroup_size(1) fn traceDispatch(){let queued=arrayLength(&lines)>=2u*p.page.x*p.page.y;var count=p.page.x*p.page.y;if(queued){count=atomicLoad(&forms[0u]);}let groups=(count+${TRACE_LANES-1}u)/${TRACE_LANES}u;atomicStore(&forms[1u],min(groups,65535u));atomicStore(&forms[2u],(groups+65534u)/65535u);atomicStore(&forms[3u],1u);}
// A smooth traced side is one complete A5 passage, just like an attached
// source curve. Its head/middle/tail define the WHOLE course once. Straight
// posts, sharp corners and courses with incompatible turns keep native runs.
var<private> tracedCenters:array<f32,${PATH}>;
fn tracedCurve(n:i32,y:i32,form:u32)->u32{
 let rows=(y+n-1)/${ROW}-y/${ROW}+1;if(n<${Math.ceil(ROW*1.5)}||rows<2||rows>${CURVE_MAX_ROWS}){return ${NONE};}
 let last=n-1;let end=min(${ROW},last);let middle=last/2;let before=max(0,middle-${ROW/2|0});let after=min(last,middle+${ROW/2|0});
 let head=(tracedCenters[end]-tracedCenters[0])/f32(end)*${ROW}.0;
 let centre=(tracedCenters[after]-tracedCenters[before])/f32(after-before)*${ROW}.0;
 let tail=(tracedCenters[last]-tracedCenters[last-end])/f32(end)*${ROW}.0;
 if(abs(head-centre)<3.0&&abs(centre-tail)<3.0){return ${NONE};}
 if(max(abs(head),max(abs(centre),abs(tail)))>34.0){return ${NONE};}
 var deviation=0.0;
 for(var i=1;i<last;i++){
  deviation=max(deviation,abs(tracedCenters[i]-mix(tracedCenters[0],tracedCenters[last],f32(i)/f32(last))));
  let before=max(0,i-8);let after=min(last,i+8);let a=vec2f(tracedCenters[i]-tracedCenters[before],f32(i-before));let b=vec2f(tracedCenters[after]-tracedCenters[i],f32(after-i));
  if(dot(a,b)<.7071*length(a)*length(b)){return ${NONE};}
 }
 if(deviation<=2.5){return ${NONE};}
 for(var i=0;i<last;i+=8){
  let to=min(i+8,last);let actual=(tracedCenters[to]-tracedCenters[i])/f32(to-i)*${ROW}.0;let t=f32(i+to)*.5/f32(last);
  let expected=select(mix(centre,tail,(t-.5)*2.0),mix(head,centre,t*2.0),t<=.5);
  if(actual*expected<0.0&&min(abs(actual),abs(expected))>3.0){return ${NONE};}
 }
 var h=curveLean(head);var m=curveLean(centre);var t=curveLean(tail);let hold=b6Key(vec2f(tracedCenters[0],f32(y)+.5),form,10u);let held=b6Held(hold);
 if(held<125u){if(curveHolds(held/25u,head)){h=held/25u;}if(curveHolds((held/5u)%5u,centre)){m=(held/5u)%5u;}if(curveHolds(held%5u,tail)){t=held%5u;}}
 // The chosen native passage, including a held profile, must keep the
 // actual row's direction. A coarse bin must not turn a shallow S backwards.
 let slopes=array<f32,5>(-24.0,-8.0,0.0,8.0,24.0);
 for(var row=0;row<rows;row++){
  let low=max(0,(y/${ROW}+row)*${ROW}-y);let high=min(last,(y/${ROW}+row+1)*${ROW}-y);if(high-low<3){continue;}
  let actual=(tracedCenters[high]-tracedCenters[low])/f32(high-low)*${ROW}.0;let phase=f32(row)/f32(rows-1);
  let selected=select(mix(slopes[m],slopes[t],(phase-.5)*2.0),mix(slopes[h],slopes[m],phase*2.0),phase<=.5);
  if(actual*selected<0.0&&min(abs(actual),abs(selected))>3.0){return ${NONE};}
 }
 b6Keep(hold,h*25u+m*5u+t);let side=select(1u,0u,tail>head);return ((side*${CURVE_LEVELS}u+h)*${CURVE_LEVELS}u+m)*${CURVE_LEVELS}u+t;
}
@compute @workgroup_size(${TRACE_LANES}) fn trace(@builtin(global_invocation_id) work:vec3u){
 let queued=arrayLength(&lines)>=2u*p.page.x*p.page.y;let slot=work.x+work.y*${65535*TRACE_LANES}u;var count=p.page.x*p.page.y;if(queued){count=atomicLoad(&forms[0u]);}if(slot>=count){return;}var pixel=slot;if(queued){pixel=lines[p.page.x*p.page.y+slot];}let id=vec3u(pixel%p.page.x,pixel/p.page.x,0u);
 let x=i32(id.x);let y=i32(id.y);let w=lineAt(x,y);if(w==0u){return;}
 let form=w>>16u;
 // Disc candidates retain their native producer until actual row admission.
 // Other incumbent whole-form classes retain their existing behavior.
 let flags=atomicLoad(&forms[form*8u+4u]);if((flags&256u)!=0u&&(flags&4096u)==0u){return;}
 let steep=(w&128u)!=0u;let weight=(w>>5u)&3u;let role=(w>>8u)&3u;nativeForm=form;nativeDirection=(w>>12u)&15u;nativeCrease=false; // A raster trace can cross line classes; only A2's pure crease paths are replaceable.
 let kind=role|(b2Band(form,role,formRows(form))<<2u)|(weight<<4u);
 feature=form;seq=0u;let key=(id.y*p.page.x+id.x)<<12u;
 // LOD (G3.3): in band m an interior line needs twice the rank (principal features only).
 let lod=select(1u,2u,b2Band(form,1u,formRows(form))<2u);
 if(steep){
  if(on(true,y,x-1)){return;}
  var b0=x;for(var k=0;k<8&&on(true,y,b0+1);k++){b0++;}
  // The path's head: the top of the steep stretch, or a branch (the stretch above walks on into another one: the
  // walk takes the leftmost continuation); a long path restarts every ${PATH} scanlines.
  if(y%${PATH}!=0){let up=span(true,y-1,x,b0);if(up.x<=up.y&&span(true,y,up.x,up.y).x==x){return;}}
  // The feature path: the line's centre on every scanline down to its end, then its runs' ends and px per row.
  var E:array<i32,${RUNS}>;var G:array<u32,${RUNS}>;
  var a=x;var b=b0;var n=0;
  loop{tracedCenters[n]=f32(a+b)*.5+.5;n++;if(n>=${PATH}||(y+n)%${PATH}==0){break;}let s=span(true,y+n,a,b);if(s.x>s.y){break;}a=s.x;b=s.y;}
  // Selection: an interior line (crease, contact) draws by its rank: that of a crease of contrast 2 running a quarter of its form's height.
  let rank=rankOf(weight,n,x,y,true);
  if(n<4||(weight<3u&&(w&0xc00u)==0u&&rank<lod*32u*u32(min(30.0,formRows(form)*${ROW/4})))){return;}
  // Runs: each the longest stretch whose centres lie within 2.5 px of its chord (tested at its quarter points). ONE
  // record per run, read at the px it moves per row (B6: the held value stays within 2 px): a flank's, or an interior line's shoulder, in band m or l (band s holds small rounds' braces).
  let wholeCurve=tracedCurve(n,y,form);
  var runs=0;var lead=0;let part=select(1u,2u,weight==3u);let flank=part|(max(b2Band(form,part,formRows(form)),1u)<<2u);
  if(wholeCurve==${NONE}){loop{
   if(lead>=n-1||runs>=${RUNS}){break;}
   var to=min(lead+8,n-1);
   loop{
    if(to>=n-1){break;}let next=min(to+8,n-1);var fits=true;
    for(var q=1;q<4;q++){let at=lead+(next-lead)*q/4;if(abs(tracedCenters[at]-mix(tracedCenters[lead],tracedCenters[next],f32(at-lead)/f32(next-lead)))>2.5){fits=false;}}
    if(!fits){break;}to=next;
   }
   var lean=(tracedCenters[to]-tracedCenters[lead])/f32(to-lead)*${ROW}.0;
   let hold=b6Key(vec2f(tracedCenters[lead],f32(y+lead)),form,6u);let old=b6Held(hold);if(old!=${NONE}&&abs(bitcast<f32>(old)-lean)<=2.0){lean=bitcast<f32>(old);}else{b6Keep(hold,bitcast<u32>(lean));}
   // D5: a run within 3 px per row (10 degrees) of upright reads the upright direction.
   E[runs]=to;G[runs]=record(flank,vec2f(select(lean,0.0,abs(lean)<=3.0),${ROW}.0),8u);runs++;lead=to;
  }
  }
  // Playback: each text row a run crosses takes the run's ONE word on the run's chord (the unit plus the run's own
  // shift per row; its pen offset centres it). A row the path only ends or starts in takes a tick.
  for(var r=y/${ROW};r<=(y+n-1)/${ROW};r++){
   let first=max(r*${ROW}-y,0);let last=min(r*${ROW}+${ROW-1}-y,n-1);let mid=r*${ROW}+8-y;if(last-first<3){continue;}
   var tick=0u;var xm=(tracedCenters[first]+tracedCenters[last])*.5;
   if(mid>last){if(first<6){continue;}}else if(mid<first){if(n-1-last<6){continue;}tick=1u;}
   else{
    if(wholeCurve!=${NONE}){
     let rows=u32((y+n-1)/${ROW}-y/${ROW}+1);let row=u32(r-y/${ROW});
     let word=table[${curvesAt}u+wholeCurve*${CURVE_STRIDE}u+(rows-1u)*rows/2u-1u+row];
     put(r,i32(round(tracedCenters[mid]))+bitcast<i32>(words(word*${WORD}u+${WORD-1}u)),word|(words(word*${WORD}u)<<18u),rank,key);continue;
    }
    var k=0;loop{if(k>=runs-1||E[k]>=mid){break;}k++;}var a=0;if(k>0){a=E[k-1];}let g=G[k];
    put(r,i32(round(mix(tracedCenters[a],tracedCenters[E[k]],f32(mid-a)/f32(E[k]-a))))+bitcast<i32>(table[g+8u]),(table[g]-1u)|(table[g+1u]<<18u),rank,key);continue;
   }
   let entry=${2*LADDER_WIDTHS}u+tick;
   put(r,i32(round(xm-f32(ladder(entry*${1+2*LADDER_GLYPHS}u+2u))*.5)),0x40000000u|entry|(1u<<18u),rank,key);
  }
  atomicAdd(&status[3],1u);
  return;
 }
 if(on(false,x,y-1)){return;}
 var b0=y;for(var k=0;k<8&&on(false,x,b0+1);k++){b0++;}
 {let s=span(false,x-1,y,b0);if(s.x<=s.y){return;}}
 // Along the line, across rows: a point every 8 px.
 var a=y;var b=b0;var xx=x;var n=1u;var chained=false;Q[0]=vec2f(f32(x)+.5,f32(a+b)*.5+.5);
 loop{
  let s=span(false,xx+1,a,b);if(s.x>s.y){break;}a=s.x;b=s.y;xx++;
  if((xx-x)%8==0){
   Q[n]=vec2f(f32(xx)+.5,f32(a+b)*.5+.5);n++;
   if(n>=${CHAIN}u){play(n,kind,rankOf(weight,1000,x,y,false),key);Q[0]=Q[n-1u];n=1u;chained=true;}
  }
 }
 let len=xx-x;let rank=rankOf(weight,len,x,y,false);
if(!chained&&(len<3||(weight<3u&&(w&0xc00u)==0u&&rank<lod*32u*u32(min(40.0,formRows(form)*${ROW/4}))))){return;}
 if(f32(xx)+.5>Q[n-1u].x){Q[n]=vec2f(f32(xx)+1.0,f32(a+b)*.5+.5);n++;}
 play(n,kind,rank,key);atomicAdd(&status[3],1u);
}
fn rowWord(row:u32,i:u32)->vec4u{let a=(row*${ROWCAP}u+i)*4u;return vec4u(pixels[a],pixels[a+1u],pixels[a+2u],pixels[a+3u]);}
fn mark(w:u32,g:u32)->vec2u{ // (address, advance) of glyph g of a row word
 if((w&0xc0000000u)==0xc0000000u){let a=(w&4095u)*${1+2*LADDER_GLYPHS}u;return vec2u(ladder(a+1u+2u*g),ladder(a+2u+2u*g));}
 if((w&0x80000000u)!=0u){let a=1u+rounds(0u)*4u+(w&0x7fffffffu)*4u;return vec2u(rounds(a+2u),rounds(a+3u));}
 if((w&0x40000000u)==0u){let a=(w&4095u)*${WORD}u;return vec2u(words(a+1u+g%words(a)),words(a+1u+${GLYPHS}u+g%words(a)));}
 let a=(w&4095u)*${1+2*LADDER_GLYPHS}u+1u+2u*(((w>>12u)&63u)+g);return vec2u(ladder(a),ladder(a+1u));
}
fn glyphs(w:u32)->u32{if((w&0xc0000000u)==0xc0000000u){return ladder((w&4095u)*${1+2*LADDER_GLYPHS}u);}if((w&0x80000000u)!=0u){return 1u;}return (w>>18u)&4095u;}
// nativeLayout has one invocation per row/workgroup. These intervals alone
// would exhaust the iPhone's 8192-byte private budget before the pen state.
var<workgroup> kept:array<vec2i,1024>;
// Pen collisions use the complete integer half-open interval, including off-page ink.
fn freePen(lo:i32,hi:i32,count:u32)->bool{
 for(var k=0u;k<count;k++){if(kept[k].x<hi&&lo<kept[k].y){return false;}}return true;
}
fn reservePen(lo:i32,hi:i32,count:u32)->u32{
 if(count>=1024u){return count;}kept[count]=vec2i(lo,hi);
 return count+1u;
}

// The row's kept glyphs until the row is laid out: (pen, advance, address, colour). legal: A5's compiled page placement,
// the gap native spaces spell that is nearest a wanted gap (lead 1 at the row's start).
// Each row already owns a seven-word-per-glyph native cache. Use that same
// storage as its layout scratch instead of two 1536-element private arrays.
// Finalization only overwrites processed indices, so unprocessed words stay
// intact while keeping large native compiler stack initializers out of B4.
var<private> outN:u32;var<private> currentSource:vec2u;var<private> currentClaim:u32;var<private> nativeRow:u32;
fn nativeSlot(index:u32)->u32{return p.field.w+8u*p.page.z+4u*p.page.w*${ROWCAP}u+(nativeRow*1536u+index)*7u;}
fn outGlyph(index:u32)->vec4i{let a=nativeSlot(index);return bitcast<vec4i>(vec4u(pixels[a],pixels[a+1u],pixels[a+2u],pixels[a+3u]));}
fn outOwner(index:u32)->vec2u{let a=nativeSlot(index);return vec2u(pixels[a+4u],pixels[a+5u]);}
fn outClaim(index:u32)->u32{return pixels[nativeSlot(index)+6u];}
fn outPen(index:u32)->i32{return bitcast<i32>(pixels[nativeSlot(index)]);}
fn swapOut(a:u32,b:u32){let aa=nativeSlot(a);let bb=nativeSlot(b);for(var k=0u;k<7u;k++){let word=pixels[aa+k];pixels[aa+k]=pixels[bb+k];pixels[bb+k]=word;}}
fn siftOut(first:u32,count:u32){var root=first;loop{var child=root*2u+1u;if(child>=count){break;}if(child+1u<count&&outPen(child)<outPen(child+1u)){child++;}if(outPen(root)>=outPen(child)){break;}swapOut(root,child);root=child;}}
// After trace, this row owns a disjoint strip of the no-longer-consumed
// line field as layout scratch. Equal/off-page pens retain the incumbent
// tie behavior, including unreserved D6 tone beside a later water crest.
fn uniqueOutPens()->bool{let base=nativeRow*p.page.x;for(var x=0u;x<p.page.x;x++){lines[base+x]=0u;}var unique=true;for(var i=0u;i<outN;i++){let pen=outPen(i);if(pen<0||pen>=i32(p.page.x)){unique=false;continue;}let at=base+u32(pen);if(lines[at]!=0u){unique=false;}lines[at]=1u;}return unique;}
// Sort unique pens in O(n log n), without repeatedly scanning every storage
// record. Exact ties retain the old selection order and final native gaps.
fn sortOut(){for(var i=outN/2u;i>0u;i--){siftOut(i-1u,outN);}for(var n=outN;n>1u;n--){swapOut(0u,n-1u);siftOut(0u,n-1u);}}

fn storeGlyph(index:u32,g:vec4i,owner:vec2u,claim:u32){let a=nativeSlot(index);pixels[a]=bitcast<u32>(g.x);pixels[a+1u]=u32(g.y);pixels[a+2u]=u32(g.z);pixels[a+3u]=bitcast<u32>(g.w);pixels[a+4u]=owner.x;pixels[a+5u]=owner.y;pixels[a+6u]=claim;}
fn hold(x:i32,advance:i32,address:u32,colour:u32){if(outN<1536u){storeGlyph(outN,vec4i(x,advance,i32(address),bitcast<i32>(colour)),currentSource,currentClaim);outN++;}}
fn legal(lead:u32,gap:i32)->i32{return i32(table[${gapsAt}u+lead*${GAP_WIDTH+1}u+u32(clamp(gap,0,${GAP_WIDTH}))]);}
// The frame's bright level: the 95th percentile of lit value (the half-stop histogram classifyPixels fills).
var<private> bright:f32;
// Exact incumbent order: rank descending, key ascending, original row
// ordinal ascending. Sorting the finite row once avoids the old O(n^2)
// repeated scan; construction and collision decisions stay unchanged.
var<workgroup> orderedWords:array<vec4u,${ROWCAP}>;
var<workgroup> orderedIds:array<u32,${ROWCAP}>;
var<workgroup> orderedMeta:array<vec2u,${ROWCAP}>;
var<workgroup> orderedClaims:array<u32,${ROWCAP}>;
fn wordBefore(a:vec4u,b:vec4u,ia:u32,ib:u32)->bool{return a.z>b.z||(a.z==b.z&&(a.w<b.w||(a.w==b.w&&ia<ib)));}
@compute @workgroup_size(64) fn sortRows(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) local:u32){
 let row=group.x;if(row>=p.page.w){return;}let n=min(atomicLoad(&status[4u+row]),${ROWCAP}u);
 if(local==0u){var limit=64u;while(limit<n){limit*=2u;}orderedIds[0]=limit;}
 // This builtin broadcasts one workgroup-uniform limit. Every lane reaches
 // the same barriers while empty rows avoid sorting all 512 queue slots.
 let limit=workgroupUniformLoad(&orderedIds[0]);workgroupBarrier();
 for(var i=local;i<limit;i+=64u){if(i<n){orderedWords[i]=rowWord(row,i);let at=p.field.w+8u*p.page.z+(row*${ROWCAP}u+i)*3u;orderedMeta[i]=vec2u(pixels[at],pixels[at+1u]);orderedClaims[i]=pixels[at+2u];}else{orderedWords[i]=vec4u(0u);orderedMeta[i]=vec2u(0u);orderedClaims[i]=0u;}orderedIds[i]=i;}
 workgroupBarrier();
 for(var size=2u;size<=limit;size*=2u){var step=size/2u;
  loop{if(step==0u){break;}
   for(var i=local;i<limit;i+=64u){let j=i^step;if(j>i){let a=orderedWords[i];let b=orderedWords[j];let ia=orderedIds[i];let ib=orderedIds[j];
    if(select(wordBefore(b,a,ib,ia),wordBefore(a,b,ia,ib),(i&size)!=0u)){orderedWords[i]=b;orderedWords[j]=a;orderedIds[i]=ib;orderedIds[j]=ia;let sourceInfo=orderedMeta[i];orderedMeta[i]=orderedMeta[j];orderedMeta[j]=sourceInfo;let claim=orderedClaims[i];orderedClaims[i]=orderedClaims[j];orderedClaims[j]=claim;}
   }}workgroupBarrier();step/=2u;
  }
 }
 for(var i=local;i<n;i+=64u){let a=(row*${ROWCAP}u+i)*4u;let word=orderedWords[i];pixels[a]=word.x;pixels[a+1u]=word.y;pixels[a+2u]=word.z;pixels[a+3u]=word.w;let sourceInfo=p.field.w+8u*p.page.z+(row*${ROWCAP}u+i)*3u;pixels[sourceInfo]=orderedMeta[i].x;pixels[sourceInfo+1u]=orderedMeta[i].y;pixels[sourceInfo+2u]=orderedClaims[i];}
}
// Conflicts: each row takes its words in rank order (ties: the lesser key); a glyph is kept where no kept
// glyph lies, so a clipped glyph takes nothing from the words after it.
@compute @workgroup_size(1) fn nativeLayout(@builtin(global_invocation_id) id:vec3u){
 let row=id.x;if(row>=p.page.w){return;}nativeRow=row;let n=min(atomicLoad(&status[4u+row]),${ROWCAP}u);
 var all=0u;for(var b=0u;b<32u;b++){all+=atomicLoad(&status[4u+p.page.w+b]);}
 var over=0u;var bin=31u;loop{over+=atomicLoad(&status[4u+p.page.w+bin]);if(over*20u>=all||bin==0u){break;}bin--;}
 bright=exp2((f32(bin)-20.0)*.5);
 // A chosen whole passage can still fail after native spacing in a row
 // containing overlapping/off-page semantic labels. Replay the unchanged
 // incumbent row once with whole candidates disabled; never consume its
 // producer just because the provisional candidate occupied an interval.
 for(var attempt=0u;attempt<2u;attempt++){
 var count=0u;var rowLoss=0u;outN=0u;
 // World labels (semantic-text residentLabelGlyphs): native text at the label's anchor, kept before every line;
 // hidden where a surface stands in front of the anchor (a negative depth bias always shows).
 for(var i=0u;i<p.page.z;i++){
  let o=p.field.w+i*4u;let l=vec4u(pixels[o],pixels[o+1u],pixels[o+2u],pixels[o+3u]);if((l.y&0xffffu)!=row){continue;}
  let k=o+p.page.z*4u;let a=bitcast<vec4f>(vec4u(pixels[k],pixels[k+1u],pixels[k+2u],pixels[k+3u]));
  if(a.w>=0.0&&textureLoad(depthField,at(i32(a.x),i32(a.y)),0).x>a.z+1e-6){continue;}
  let pen=bitcast<i32>(l.x);currentSource=vec2u(0u);currentClaim=0u;hold(pen,i32(l.y>>16u),l.z,l.w);count=reservePen(pen,pen+i32(l.y>>16u),count);
 }
 for(var done=0u;done<n;done++){
  let e=rowWord(row,done);if(e.z==0u){break;}var pen=bitcast<i32>(e.x);let sourceInfo=p.field.w+8u*p.page.z+(row*${ROWCAP}u+done)*3u;currentSource=vec2u(pixels[sourceInfo],pixels[sourceInfo+1u]);currentClaim=pixels[sourceInfo+2u];
  if(attempt>0u&&(currentSource.y&0x30000000u)!=0u){continue;}
  // A whole round retains its exact owner's ink, even when its centre is occluded.
  let tone=(e.y&0xc0000000u)==0xc0000000u;let round=(e.y&0xc0000000u)==0x80000000u;var tint=0u;
  if(round){tint=formInk(e.w>>12u);}
  if((currentSource.y&0x30000000u)!=0u){
   let members=glyphs(e.y);var width=0;for(var g=0u;g<members;g++){width+=i32(mark(e.y,g).y);}
   let paper=select(0,2,tone);
   // A5 native gaps move a requested pen by at most11px. Reserve that
   // final-fit margin before a whole passage can occupy an interval.
   if(width>0&&width<256&&members<8u&&count<1024u&&outN+members<=1536u&&pen>=0&&pen+width+11<=i32(p.page.x)&&freePen(pen-paper,pen+width+paper,count)){
    let start=pen;let baseSource=currentSource;
    for(var g=0u;g<members;g++){let a=mark(e.y,g);currentSource=vec2u(baseSource.x,baseSource.y|(u32(width)<<16u)|(members<<24u)|(g<<4u));hold(pen,i32(a.y),a.x,ink(pen+i32(a.y)/2,i32(row)*${ROW}+8));pen+=i32(a.y);}count=reservePen(start,pen,count);
   }else{rowLoss+=members;}
   continue;
  }
  for(var g=0u;g<glyphs(e.y);g++){
   let a=mark(e.y,g);let hi=pen+i32(a.y);let free=freePen(pen,hi,count);
   if(free){if(!round){tint=ink(pen+i32(a.y)/2,i32(row)*${ROW}+8);}hold(pen,i32(a.y),a.x,tint);count=reservePen(pen,hi,count);}else{rowLoss++;}
   pen=hi;
  }
 }
 // D6 region tone (agreed design: n.L in fixed bands, one constant world-anchored pattern per region, lit faces paper,
 // cleared around the strokes): a surface that turns from the key light (n.L under .15) takes dots, every other node
 // where it grazes the light, a colon where it faces away. A scene with no directional light (an interior) reads the
 // surface's lit value against the frame's bright level (the 95th percentile) instead: a third of it and under is
 // sparse, a tenth dense. LOD: no tone on a form in B2's smallest band.
 let top=bright;currentSource=vec2u(0u);currentClaim=0u;
 for(var x=0;x+8<=i32(p.page.x);x+=8){
  let q=at(x+4,i32(row)*${ROW}+8);let c=d10At(q,extent(),p.worldFromClip);if(!c.on){continue;}
  let form=b2Form(c.o);if(form==0u||protectedPaper(vec2i(x+4,i32(row)*${ROW}+8),form)){continue;}let seen=atomicLoad(&forms[form*8u+4u]);let lit=dot(textureLoad(colorField,q,0).rgb,vec3f(.2126,.7152,.0722));
  if((seen&2048u)!=0u){
   // Water: a sparse field of wave crests anchored to the world. One world cell in five (two glyphs wide at its depth, a
   // power of two) on the liquid's level plane (its height to half a unit, held, met by the eye ray: the waves moving under a
   // still camera move nothing) carries a crest, drawn in the page cell its centre falls in.
   let m=vec2f(q)+vec2f(.5);let w=d10Unproject(m,c.d,extent(),p.worldFromClip);let eye=d10Unproject(m,1.0,extent(),p.worldFromClip);
   let up=abs(c.n);let u=select(select(1u,0u,up.x>up.y),2u,up.z>up.y&&up.z>up.x);var level=round(w[u]*2.0)*.5;let fall=w[u]-eye[u];
   // B6: the form's held level stays while its surface is within .6 of it (a level near a half step does not flip).
   let lake=((form*0x9e3779b1u)^0x7f4a7c15u)|1u;let was=b6Held(lake);if(was!=${NONE}&&abs(w[u]-bitcast<f32>(was))<.6){level=bitcast<f32>(was);}else{b6Keep(lake,bitcast<u32>(level));}
   if(abs(fall)<1e-6){continue;}let hit=eye+(w-eye)*((level-eye[u])/fall);let flat=vec2f(hit[(u+1u)%3u],hit[(u+2u)%3u]);
   let wide=distance(d10Unproject(m+vec2f(16.0*f32(p.field.x)/p.rect.z,0.0),c.d,extent(),p.worldFromClip),w)*distance(hit,eye)/max(distance(w,eye),1e-6);
   let s=2.0*exp2(round(log2(max(wide,1e-6))));
   let g=vec2i(floor(flat/s));var h=(u32(g.x)*0x9e3779b1u)^(u32(g.y)*0x85ebca77u);h^=h>>15u;h*=0x2c1b3c6du;h^=h>>12u;if(h%5u!=0u){continue;}
   let mid=(vec2f(g)+vec2f(.5))*s;var at3=vec3f(level);at3[(u+1u)%3u]=mid.x;at3[(u+2u)%3u]=mid.y;
   let k=p.clipFromWorld*vec4f(at3,1.0);let a=p.rect.xy+(k.xy/k.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;
   if(k.w<=0.0||i32(floor(a.x/8.0))*8!=x||i32(floor(a.y/${ROW}.0))!=i32(row)){continue;}
   // Centred on the anchor's own column: a turning camera slides the crest by pixels.
   let pen=i32(a.x)-8;var clear=true;for(var j=0u;j<count;j++){if(kept[j].x<pen+19&&pen-3<kept[j].y){clear=false;break;}}
   if(clear){hold(pen,16,ladder(${(2*LADDER_WIDTHS+STEEP.indexOf('⌒'))*(1+2*LADDER_GLYPHS)+1}u),ink(pen+8,i32(row)*${ROW}+8));if(count<1024u){kept[count]=vec2i(pen,pen+16);count++;}}
   continue;
  }
  var v=dot(c.n,p.light.xyz);
  // A cast shadow: a surface that faces the light yet shows under a quarter of its form's brightest lit value.
  if(p.light.w!=0.0&&v>=.15&&lit<.25*formLit(form)){v=0.0;}
  if(p.light.w==0.0){let r=lit/top;v=select(select(.2,0.0,r<.33),-.4,r<.1);}
  if(v>=.15||b2Band(form,1u,formRows(form))==0u){continue;}
  // The pattern is a lattice in the surface's own plane, anchored to the world: nodes one glyph apart at their depth (a
  // power of two) on the two axes the surface lies along; a grazing face takes every other node. A node draws in the
  // page cell its projection falls in, centred on its own column, so the pattern moves with its surface.
  let m=vec2f(q)+vec2f(.5);let w=d10Unproject(m,c.d,extent(),p.worldFromClip);
  let s=exp2(round(log2(max(distance(d10Unproject(m+vec2f(8.0*f32(p.field.x)/p.rect.z,0.0),c.d,extent(),p.worldFromClip),w),1e-6))));
  let up=abs(c.n);let u=select(select(1u,0u,up.x>up.y),2u,up.z>up.y&&up.z>up.x);let i=(u+1u)%3u;let j=(u+2u)%3u;
  let g=vec2i(floor(vec2f(w[i],w[j])/s));if(v>=-.2&&((g.x+g.y)&1)!=0){continue;}
  let mid=(vec2f(g)+vec2f(.5))*s;var node=w;node[i]=mid.x;node[j]=mid.y;node[u]=w[u]-(c.n[i]*(mid.x-w[i])+c.n[j]*(mid.y-w[j]))/c.n[u];
  let k=p.clipFromWorld*vec4f(node,1.0);let at2=p.rect.xy+(k.xy/k.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;
  if(k.w<=0.0||i32(floor(at2.x/8.0))*8!=x||i32(floor(at2.y/${ROW}.0))!=i32(row)){continue;}
  let e=(${2*LADDER_WIDTHS+STEEP.indexOf('.')}u+select(0u,1u,v<-.6))*${1+2*LADDER_GLYPHS}u;let wide=i32(ladder(e+2u));let pen=i32(at2.x)-wide/2;
  let free=freePen(pen-2,pen+wide+2,count);
  if(free){hold(pen,wide,ladder(e+1u),ink(pen+wide/2,i32(row)*${ROW}+8));}
 }
 // Native text: the row's glyphs in pen order each take the legal gap nearest the wanted one from the glyph before.
 let penOrdered=uniqueOutPens();if(penOrdered){sortOut();}
 var cursor=0;var wholeAccepted=false;var replay=false;var finalCount=0u;
 for(var i=0u;i<outN;i++){
  var m=i;if(!penOrdered){for(var j=i+1u;j<outN;j++){if(outPen(j)<outPen(m)){m=j;}}}
  let g=outGlyph(m);let ownership=outOwner(m);let claim=outClaim(m);if(m!=i){storeGlyph(m,outGlyph(i),outOwner(i),outClaim(i));}
  let whole=(ownership.y&0x30000000u)!=0u;let member=(ownership.y>>4u)&15u;let lead=select(0u,1u,cursor==0);var gap=0;
  if(whole&&member>0u){if(!wholeAccepted){continue;}}
  else{
   gap=legal(lead,g.x-cursor);
   let hk=((row*0x9e3779b1u)^(u32(g.z)*0x85ebca77u)^(u32(g.x+8)/16u*0xc2b2ae3du))|1u;let was=bitcast<i32>(b6Held(hk));
   if(was>=cursor&&abs(was-g.x)<=3&&legal(lead,was-cursor)==was-cursor){gap=was-cursor;}
   b6Keep(hk,u32(cursor+gap));
  }
  let pen=cursor+gap;
  if(whole&&member==0u){
   let width=i32((ownership.y>>16u)&255u);wholeAccepted=pen+width<=i32(p.page.x);
   if(!wholeAccepted){replay=true;break;}
  }
  if(pen+g.y>i32(p.page.x)){rowLoss++;continue;}
  let cache=nativeSlot(finalCount);finalCount++;
  pixels[cache]=bitcast<u32>(pen);pixels[cache+1u]=u32(g.y);pixels[cache+2u]=u32(g.z);pixels[cache+3u]=bitcast<u32>(g.w);pixels[cache+4u]=ownership.x;pixels[cache+5u]=ownership.y;pixels[cache+6u]=claim;
  cursor=pen+g.y;
 }
 if(replay&&attempt==0u){continue;}
 // Commit only a complete row. A failed provisional layout cannot leave
 // selected claims or replacement coverage behind for another row to read.
 for(var i=0u;i<finalCount;i++){
  let a=nativeSlot(i);let provenance=pixels[a+5u];let claim=pixels[a+6u];
  if((provenance&0x20000000u)!=0u&&claim!=0u&&((provenance>>4u)&15u)==0u){pixels[claimSlot(claim)]=1u;}
 }
 atomicStore(&status[4u+p.page.w+32u+row],finalCount);atomicAdd(&status[1],rowLoss);break;
 }
}
// Layout has committed each row. Coverage now visits its surviving source
// glyphs in parallel, without a row's serial placement loop filling all ink
// rectangles. The same owner/direction union is complete before publication.
@compute @workgroup_size(64) fn coverSelectedFeatures(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let row=group.x;if(row>=p.page.w){return;}nativeRow=row;let count=atomicLoad(&status[4u+p.page.w+32u+row]);
 for(var i=lane;i<count;i+=64u){let a=nativeSlot(i);let provenance=pixels[a+5u];let owner=pixels[a+4u];
  if((provenance&0x88000000u)==0x80000000u&&owner!=0u){coverFeatureGlyph(i32(row),bitcast<i32>(pixels[a]),pixels[a+2u],owner,provenance&15u);}
 }
}
// All source coverage is complete before this dispatch. Native crease
// removal preserves every later pen and is allowed only when the enlarged
// gap is exactly spellable with native spaces (or is trailing paper).
@compute @workgroup_size(1) fn publish(@builtin(global_invocation_id) id:vec3u){
 let row=id.x;if(row>=p.page.w){return;}let n=atomicLoad(&status[4u+p.page.w+32u+row]);let base=p.field.w+8u*p.page.z+4u*p.page.w*${ROWCAP}u+row*1536u*7u;var cursor=0;var leading=1u;
 for(var i=0u;i<n;i++){
  let a=base+i*7u;let pen=bitcast<i32>(pixels[a]);let advance=pixels[a+1u];let address=pixels[a+2u];let owner=pixels[a+4u];let provenance=pixels[a+5u];
  let claim=pixels[a+6u];let replaced=(provenance&0x08000000u)!=0u&&claim!=0u&&pixels[claimSlot(claim)]==1u;
  if(replaced||((provenance&0x40000000u)!=0u&&owner!=0u&&glyphCovered(row,pen,address,owner,provenance&15u))){
   if(i+1u==n){continue;}let wanted=bitcast<i32>(pixels[a+7u])-cursor;if(legal(leading,wanted)==wanted){continue;}
  }
  emit(pen,row,address,pixels[a+3u]);cursor=pen+i32(advance);leading=0u;
 }
}
// This comparison is the actual selected line field and the same visible
// source intervals, before any glyph replaces them. It never displays mesh colour.
@compute @workgroup_size(16,16) fn drawUnderdrawing(@builtin(global_invocation_id) id:vec3u){
 if(id.x>=p.page.x||id.y>=p.page.y){return;}let i=id.y*p.page.x+id.x;
 let selected=lines[i]!=0u;var authored=false;
 if(arrayLength(&forms)>${FEATURE_PIXELS_AT}u){authored=(atomicLoad(&forms[${FEATURE_PIXELS_AT}u+p.page.x*p.page.y+i])&1u)!=0u;}
 textureStore(underdrawingField,vec2i(id.xy),vec4f(vec3f(select(1.0,0.0,selected||authored)),1.0));
}
@compute @workgroup_size(1) fn seal(){let n=atomicLoad(&status[0]);atomicStore(&status[0],min(n,p.field.z));}
`;

export class Articulation {
 private pipelines!:Record<typeof STEPS[number],GPUComputePipeline>;
 private readonly pipelineSource:string;private readonly sourceConstructSource:string;private readonly pipelineLayout:GPUPipelineLayout;private preparation?:Promise<void>;private worldPreparation?:Promise<void>;private worldPrepared=false;
 private readonly layout:GPUBindGroupLayout;
 private readonly table:GPUBuffer;
 /** B2 inputs: the bank's band edges per class; the held band per form x class and the form keys (persist across frames). */
 private readonly edges:GPUBuffer;private readonly held:GPUBuffer;
 private pending:(()=>void)[]=[];
 private readonly device:GPUDevice;
 /** A2: the part labels (mesh-part-graph PartSources) and a 1x1 'no face' field for a field without one. */
 private readonly noFaces:GPUTexture;private readonly noUnderdrawing:GPUTexture;
 constructor(device:GPUDevice,private readonly glyphs:readonly NativeGlyph[],private readonly partSources:PartSources){
  this.noUnderdrawing=device.createTexture({label:'MAIN inactive underdrawing',size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.STORAGE_BINDING});
  this.noFaces=device.createTexture({label:'MAIN no source faces',size:[1,1],format:'rg32uint',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
  device.queue.writeTexture({texture:this.noFaces},Uint32Array.of(0xfffffffe,0xffffffff),{bytesPerRow:8},[1,1]);
  this.device=device;
  // A5: the one resident vocabulary of whole role-bank words; A6: the round templates by rows.
  const {table,words,rounds,ladders,gaps,curves,ink,arches,flats}=residentVocabulary(glyphs);
  const sizes=Array.from({length:rounds[0]!},(_,s)=>rounds[1+s*4]!);
  if(sizes.some((rows,s)=>rows!==sizes[0]!+s))throw Error('A6 round templates must cover consecutive row counts');
  const parts=[table,words,rounds,ladders,gaps,curves,ink,arches,flats],at=parts.map((_,i)=>parts.slice(0,i).reduce((n,p)=>n+p.length,0));
  this.table=device.createBuffer({label:'MAIN A5 vocabulary + A6 rounds + ladders',size:4*(at[8]!+flats.length),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
  parts.forEach((part,i)=>device.queue.writeBuffer(this.table,4*at[i]!,part));
  const edges=bandEdges();
  this.edges=device.createBuffer({label:'MAIN B2 band edges',size:edges.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
  device.queue.writeBuffer(this.edges,0,edges);
  this.held=device.createBuffer({label:'MAIN B2 held bands + form keys, B6 held spellings',size:B2_HELD_BYTES+B6_BYTES,usage:GPUBufferUsage.STORAGE});
  const storage=(type:GPUBufferBindingType)=>({visibility:GPUShaderStage.COMPUTE,buffer:{type}});
  const texture=(binding:number,sampleType:GPUTextureSampleType)=>({binding,visibility:GPUShaderStage.COMPUTE,texture:{sampleType}});
  this.layout=device.createBindGroupLayout({label:'MAIN B4 articulation',entries:[
   {binding:0,...storage('uniform')},texture(1,'unfilterable-float'),texture(2,'uint'),{binding:3,...storage('storage')},
   {binding:4,...storage('read-only-storage')},{binding:6,...storage('storage')},{binding:7,...storage('storage')},
   texture(10,'unfilterable-float'),texture(9,'unfilterable-float'),texture(13,'unfilterable-float'),{binding:11,...storage('storage')},{binding:12,...storage('storage')},
   {binding:17,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:'write-only',format:'rgba8unorm'}},{binding:15,...storage('uniform')},{binding:16,...storage('storage')},texture(5,'uint'),{binding:8,...storage('read-only-storage')}]});
  const program=(storage:'private'|'workgroup')=>shader(at[1]!,at[2]!,at[3]!,at[4]!,sizes[0]!,sizes.at(-1)!,at[5]!,at[6]!,at[7]!,storage,at[8]!);
  this.pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[this.layout]});this.pipelineSource=program('private');
  // One leader owns a cooperative path's arrays. Store them once per
  // workgroup instead of reserving identical private arrays for every lane.
  // Authored/trace kernels keep their independent per-invocation arrays.
  this.sourceConstructSource=program('workgroup');
 }
 /** Warm one native dependency closure at a time. Synchronous creation of
  * every large entry can monopolize the browser GPU service through its
  * watchdog interval before the engine's other warm promises can settle. */
 prepare(onProgress?:(entry:string)=>void):Promise<void>{
  return this.preparation??=this.preparePipelines(onProgress);
 }
 private async preparePipelines(onProgress?: (entry:string)=>void):Promise<void>{
  const pipelines={} as typeof this.pipelines;
  for(const entryPoint of STEPS){
   if(entryPoint==='authoredConstruct')continue;
   onProgress?.(entryPoint);
   const module=this.device.createShaderModule({label:`MAIN B4 ${entryPoint}`,code:isolateComputeEntry(entryPoint==='sourceConstruct'?this.sourceConstructSource:this.pipelineSource,entryPoint)});
   pipelines[entryPoint]=await this.device.createComputePipelineAsync({label:`MAIN B4 ${entryPoint}`,layout:this.pipelineLayout,compute:{module,entryPoint}});
  }
  this.pipelines=pipelines;
 }
 /** World paths are optional. Keep their expensive dependency closure out
  * of the first view until a caller actually supplies world-space paths. */
 get worldPathsReady():boolean{return this.worldPrepared;}
 prepareWorldPaths():Promise<void>{
  return this.worldPreparation??=(async()=>{
   await this.prepare();
   const entryPoint='authoredConstruct',module=this.device.createShaderModule({label:`MAIN B4 ${entryPoint}`,code:isolateComputeEntry(this.pipelineSource,entryPoint)});
   this.pipelines.authoredConstruct=await this.device.createComputePipelineAsync({label:`MAIN B4 ${entryPoint}`,layout:this.pipelineLayout,compute:{module,entryPoint}});
   this.worldPrepared=true;
  })();
 }
 /** `scene`: the authored feature path count (PartSources.lines), this view's clip matrix and the unit direction toward the key light. */
 encode(encoder:GPUCommandEncoder,field:SurfaceField,width:number,height:number,rect:{x:number;y:number;width:number;height:number},scene?:{paths:number;worldPaths?:boolean;clipFromWorld:ArrayLike<number>;light?:ArrayLike<number>;underdrawing?:boolean;labels?:{words:Uint32Array;anchors:Float32Array;count:number}}):Promise<ArticulationResult>{
  if(scene&&scene.paths>0&&scene.worldPaths!==false&&!this.worldPrepared)throw Error('World path program has not finished preparing');
  const device=this.device,rows=Math.floor(height/ROW),capacity=Math.max(1,rows*Math.ceil(width/3)),hasFeatures=this.partSources.hasRigidFeatures||!!scene?.paths;
  const underdrawing=scene?.underdrawing?device.createTexture({label:'MAIN same-pose selected underdrawing',size:[width,height],format:'rgba8unorm',usage:GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING}):undefined;
  const nativeAt=Math.max(4,width*height,rows*ROWCAP*4),labels=scene?.labels;
  const params=device.createBuffer({label:'MAIN B4 parameters',size:192,usage:GPUBufferUsage.UNIFORM,mappedAtCreation:true});
  const range=params.getMappedRange();new Uint32Array(range,0,4).set([width,height,scene?.labels?.count??0,rows]);new Float32Array(range,16,4).set([rect.x,rect.y,rect.width,rect.height]);
  new Uint32Array(range,32,4).set([field.width,field.height,capacity,nativeAt]);new Float32Array(range,48,16).set(field.worldFromClip);if(scene){new Float32Array(range,112,16).set(scene.clipFromWorld);if(scene.light)new Float32Array(range,176,4).set([scene.light[0]!,scene.light[1]!,scene.light[2]!,1]);}params.unmap();
  const pixels=device.createBuffer({label:'MAIN B3 pixel classes + B4 row words + native text',size:4*nativeAt+32*(labels?.count??0)+rows*ROWCAP*16+rows*1536*28,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
  if(labels?.count){device.queue.writeBuffer(pixels,4*nativeAt,labels.words);device.queue.writeBuffer(pixels,4*nativeAt+16*labels.count,labels.anchors);}
  const forms=device.createBuffer({label:'MAIN B2 form state and native source pose',size:hasFeatures||underdrawing?4*(FEATURE_PIXELS_AT+width*height*(underdrawing||this.partSources.hasProtectedPaper?2:1)):4*POSES_AT+SOURCE_POSE_BYTES,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
  const queueLines=width*height*8<=Math.min(device.limits.maxStorageBufferBindingSize,device.limits.maxBufferSize);
  const linePixels=device.createBuffer({label:'MAIN B4 line pixels + complete trace queue',size:Math.max(16,width*height*(queueLines?8:4)),usage:GPUBufferUsage.STORAGE});
  const tapeWords=device.createBuffer({label:'MAIN B4 native tape',size:capacity*GPU_NATIVE_WORD_BYTES,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
  const status=device.createBuffer({label:'MAIN B4 status',size:16+rows*8+128,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
  encoder.clearBuffer(status);encoder.clearBuffer(forms);
  encoder.copyBufferToBuffer(field.bounds,0,forms,4*BOUNDS_AT,BOUND_BYTES);
  if(field.poses)encoder.copyBufferToBuffer(field.poses,0,forms,4*POSES_AT,SOURCE_POSE_BYTES);
  const read=device.createBuffer({label:'MAIN B4 status readback',size:20,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const group=device.createBindGroup({layout:this.layout,entries:[{binding:0,resource:{buffer:params}},{binding:1,resource:field.textures[1]!.createView()},
   {binding:2,resource:field.textures[3]!.createView()},{binding:3,resource:{buffer:linePixels}},{binding:4,resource:{buffer:this.table}},
   {binding:6,resource:{buffer:tapeWords}},{binding:7,resource:{buffer:status}},
   {binding:10,resource:field.textures[0]!.createView()},{binding:9,resource:field.textures[4]!.createView()},{binding:13,resource:field.textures[2]!.createView()},{binding:11,resource:{buffer:pixels}},{binding:12,resource:{buffer:forms}},
   {binding:15,resource:{buffer:this.edges}},{binding:16,resource:{buffer:this.held}},
   {binding:17,resource:(underdrawing??this.noUnderdrawing).createView()},{binding:5,resource:(field.faces??this.noFaces).createView()},{binding:8,resource:this.partSources.binding()}]});
  const featureDispatch=hasFeatures?device.createBuffer({label:'MAIN B1 visible feature dispatch',size:12,usage:GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_DST}):undefined;
  const traceWork=device.createBuffer({label:'MAIN complete line dispatch',size:12,usage:GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_DST});
  let pass=encoder.beginComputePass({label:'MAIN B3 line classes + B2 level + B4 paths and playback'});pass.setBindGroup(0,group);
  const grid=(step:'classifyPixels'|'orient'|'anchors'|'posed'|'placeCorners'|'drawUnderdrawing')=>{pass.setPipeline(this.pipelines[step]);pass.dispatchWorkgroups(Math.ceil(width/16),Math.ceil(height/16));};
  pass.setPipeline(this.pipelines.roll);pass.dispatchWorkgroups(B6_KINDS/64);grid('classifyPixels');
  if(featureDispatch){pass.end();encoder.copyBufferToBuffer(forms,4*FEATURE_QUEUE_AT,featureDispatch,0,12);pass=encoder.beginComputePass({label:'MAIN B1 native features + B4 construction'});pass.setBindGroup(0,group);}
  grid('orient');
  pass.setPipeline(this.pipelines.roundForms);pass.dispatchWorkgroups(Math.ceil(65520/64));
  const net=(step:'netRows'|'netPlace'|'network')=>{pass.setPipeline(this.pipelines[step]);pass.dispatchWorkgroups(NET/64);};
  grid('posed');grid('placeCorners');if(field.poses){pass.setPipeline(this.pipelines.nativePosed);pass.dispatchWorkgroups(SOURCE_POSE_SLOTS/64);}net('netRows');net('netPlace');grid('anchors');
  if(featureDispatch){pass.setPipeline(this.pipelines.sourceConstruct);pass.dispatchWorkgroupsIndirect(featureDispatch,0);}
  if(scene&&scene.paths>0&&scene.worldPaths!==false){pass.setPipeline(this.pipelines.authoredConstruct);pass.dispatchWorkgroups(Math.min(65535,Math.ceil(scene.paths/64)),Math.ceil(scene.paths/(65535*64)));}
  if(underdrawing)grid('drawUnderdrawing');
  net('network');pass.setPipeline(this.pipelines.traceDispatch);pass.dispatchWorkgroups(1);pass.end();
  encoder.copyBufferToBuffer(forms,4,traceWork,0,12);pass=encoder.beginComputePass({label:'MAIN B3 complete line tracing + native layout'});pass.setBindGroup(0,group);pass.setPipeline(this.pipelines.trace);pass.dispatchWorkgroupsIndirect(traceWork,0);
  if(featureDispatch){pass.setPipeline(this.pipelines.sourceTone);pass.dispatchWorkgroupsIndirect(featureDispatch,0);}
  if(scene&&scene.paths>0){pass.setPipeline(this.pipelines.authoredTone);pass.dispatchWorkgroups(Math.min(65535,Math.ceil(scene.paths/64)),Math.ceil(scene.paths/(65535*64)));}
  pass.setPipeline(this.pipelines.sortRows);pass.dispatchWorkgroups(Math.max(1,rows));
  pass.setPipeline(this.pipelines.nativeLayout);pass.dispatchWorkgroups(Math.max(1,rows));
  if(hasFeatures){pass.setPipeline(this.pipelines.coverSelectedFeatures);pass.dispatchWorkgroups(Math.max(1,rows));}
  pass.setPipeline(this.pipelines.publish);pass.dispatchWorkgroups(Math.max(1,rows));
  pass.setPipeline(this.pipelines.seal);pass.dispatchWorkgroups(1);pass.end();
  encoder.copyBufferToBuffer(status,0,read,0,16);
  if(field.poses)encoder.copyBufferToBuffer(field.poses,0,read,16,4);
  const release=()=>{tapeWords.destroy();status.destroy();underdrawing?.destroy();};
  return new Promise<ArticulationResult>((resolve,reject)=>{this.pending.push(()=>{
   params.destroy();linePixels.destroy();pixels.destroy();forms.destroy();featureDispatch?.destroy();traceWork.destroy();
   read.mapAsync(GPUMapMode.READ).then(()=>{
    const [glyphCount,unresolvedWords,overflow,chains,poseOverflow]=new Uint32Array(read.getMappedRange().slice(0));
    // D1: a clipped glyph is reported, never hidden; overflow is a capacity failure.
    const seal=issueGpuNativeTapeSeal({flags:overflow?1:0,scalarCount:glyphCount!,capacity});
    resolve({resident:{underdrawing,tape:{words:tapeWords,count:status,countOffsetBytes:0,capacity,width,height,fontAddressCount:this.glyphs.length,seal},glyphCount:glyphCount!,
     // Export on demand: the displayed tape read back as ONE page neighbourhood, each glyph at its pen and row owning its
     // whole ink. The tape carries no source provenance.
     read:async()=>{
      const n=Math.min(glyphCount!,capacity),copy=device.createBuffer({size:Math.max(32,n*GPU_NATIVE_WORD_BYTES),usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ}),e=device.createCommandEncoder();
      const S=GPU_NATIVE_WORD_STRIDE;let w:Uint32Array;
      try{
       e.copyBufferToBuffer(tapeWords,0,copy,0,copy.size);device.queue.submit([e.finish()]);await copy.mapAsync(GPUMapMode.READ);
       w=new Uint32Array(copy.getMappedRange().slice(0));
      }finally{copy.destroy();}
      const occurrences=Array.from({length:n},(_,i)=>{const g=this.glyphs[w[i*S+5]!]!;
       return {id:`b4:${i}`,text:[...g.text][0]!,x:w[i*S+3]!,row:w[i*S+4]!,foreground:w[i*S+10]!,contributions:[{source:'b4',kind:'path' as const,pixels:g.points.map((_,k)=>k)}]};});
      return {groups:[{group:{id:'b4',occurrences,contacts:[],paper:[],requiredSources:[]},support:{configuration:'b4-tape',points:new Map(),owners:[]},owners:[]}]};
     },release},unresolved:poseOverflow?['B1 native junction capacity: incumbent retained']:[],sourceLines:chains,unresolvedWords});
   }).catch(error=>{release();reject(error);}).finally(()=>{read.destroy();});
  });});
 }
 /** After the host submits the encoder: start the status readback of every encoded frame. */
 submitted():void{for(const start of this.pending.splice(0))start();}
 dispose():void{this.table.destroy();this.edges.destroy();this.held.destroy();this.noFaces.destroy();this.noUnderdrawing.destroy();}
}
