import { common } from './view-shader.js';
import { clearRoundFlag, closedRoundFlag, closedRoundTest } from './radial-source.js';
// Lines of the picture that a round glass is about to cover. They join the
// line evidence of their text cell, where authored lines already are.
export const through = common + `
@group(0) @binding(4) var glass:texture_2d<f32>;
@group(0) @binding(5) var glassTraits:texture_2d<u32>;
@group(0) @binding(6) var glassDepth:texture_depth_2d;
@group(0) @binding(7) var<storage,read_write> evidence:array<atomic<u32>>;
@compute @workgroup_size(8,8) fn through(@builtin(global_invocation_id) id:vec3u){
 let p=vec2i(id.xy);let size=vec2i(view.extent.xy);let cell=id.xy/vec2u(16,17);let local=id.xy%vec2u(16,17);
 if(any(p>=size)||textureLoad(glass,p,0).w==0.0||!(${closedRoundTest('textureLoad(glassTraits,p,0).x')})){return;}
 let a=contourAt(p);
 if(a.w==0.0||depthAt(p)>textureLoad(glassDepth,p,0)){return;}
 let base=(cell.y*view.extent.z+cell.x)*8u+min(1u,local.y/8u);
 let bit=1u<<((min(15u,local.y)%8u)/2u*8u+local.x/2u);
 for(var d=0;d<4;d++){
  let step=select(vec2i(1,0),vec2i(0,1),d>=2)*select(1,-1,(d&1)!=0);
  let q=p+step;if(any(q<vec2i(0))||any(q>=size)){continue;}
  let b=contourAt(q);
  let limit=stepLimit(max(a.w,b.w));
  var line=all(a.xyz==vec3f(0))||b.w==0.0||b.w-a.w>limit;
  if(line&&b.w>0.0&&any(a.xyz!=vec3f(0))&&dot(a.xyz,b.xyz)>0.985){
   // A plane seen at a low angle steps in depth without an edge.
   let c=contourAt(clamp(p-step,vec2i(0),size-1));
   line=c.w==0.0||abs(2.0*a.w-b.w-c.w)>=0.8*limit;
  }
  // One pixel of a fold, on the side both axes agree on.
  line=line||((d&1)==0&&abs(a.w-b.w)<=limit&&dot(a.xyz,b.xyz)<0.72);
  if(line){atomicOr(&evidence[base+select(0u,2u,d>=2)],bit);}
 }
}`;
/** One triangle over the whole picture. */
export const page = `@vertex fn page(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{return vec4f(f32(i&1u)*4-1,f32(i>>1u)*4-1,0,1);}`;
// Glass leaves the picture's surfaces alone and draws its own edges, in the
// same form as an authored path: no normal, its owner, and its real depth.
// A closed round is spelled from its whole disc, crown to return, so it goes
// in as the solid it is, depth included: the crown asks the depth what lies
// beyond it. The through pass has kept the lines it covers.
export const glassEdges = page + `
@group(0) @binding(0) var surface:texture_2d<f32>;
@group(0) @binding(1) var owners:texture_2d<u32>;
@group(0) @binding(2) var traits:texture_2d<u32>;
@group(0) @binding(3) var depth:texture_depth_2d;
struct Edge {@location(0) surface:vec4f,@location(1) owner:vec2u,@location(2) traits:u32,@builtin(frag_depth) depth:f32}
@fragment fn rim(@builtin(position) at:vec4f)->Edge{
 let p=vec2i(at.xy);let a=textureLoad(surface,p,0);
 if(a.w==0.0){discard;}
 let owner=textureLoad(owners,p,0).xy;let own=textureLoad(traits,p,0).x;
 if(${closedRoundTest('own')}){discard;}
 let size=vec2i(textureDimensions(surface));
 var edge=false;
 for(var k=0;k<4;k++){
  let q=p+select(vec2i(1,0),vec2i(0,1),k>=2)*select(1,-1,(k&1)!=0);
  if(any(q<vec2i(0))||any(q>=size)){continue;}
  let b=textureLoad(surface,q,0);let other=textureLoad(owners,q,0).xy;
  let front=b.w==0.0||a.w>b.w*1.025||(any(owner!=other)&&a.w>=b.w);
  // One pixel of a fold, on the side both axes agree on.
  let fold=(k&1)==0&&all(owner==other)&&dot(a.xyz,b.xyz)<0.72;
  edge=edge||front||fold;
 }
 if(!edge){discard;}
 // An edge is a line: the marks of the box or wheel it belongs to stay out.
 return Edge(vec4f(0,0,0,a.w),owner,(own&~${closedRoundFlag | 15}u)|2u,textureLoad(depth,p,0));
}
@fragment fn round(@builtin(position) at:vec4f)->Edge{
 let p=vec2i(at.xy);let a=textureLoad(surface,p,0);let own=textureLoad(traits,p,0).x;
 if(a.w==0.0||!(${closedRoundTest('own')})){discard;}
 return Edge(a,textureLoad(owners,p,0).xy,own|${clearRoundFlag}u,textureLoad(depth,p,0));
}`;
/** A line never writes its depth, and a solid always does. */
export const glassPasses = [{ entry: 'rim', depth: false }, { entry: 'round', depth: true }];
