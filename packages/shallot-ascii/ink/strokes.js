// What the pictures show in each cell: which lines are there now, which of them
// go on from the page before, and where one may meet another.
import { id, indices } from './font.js';
import { uprightEdges } from './upright-edges.js';
import { localLighting, materialTone, nativePaint, programPaint, surfaceMarks, unlitFlag } from '../surface/surface-paint.js';
export const strokes = `
@group(0) @binding(4) var<storage,read_write> marks:array<Mark>;
@group(0) @binding(5) var<storage,read_write> command:array<atomic<u32>>;
@group(0) @binding(6) var<storage,read_write> spans:array<vec4u>;
@group(0) @binding(7) var<storage,read> labels:array<Mark>;
@group(0) @binding(11) var<storage,read_write> history:array<vec4u>;
fn pixelOf(q:vec4f)->vec2f{
 return (q.xy/q.w*vec2f(0.5,-0.5)+0.5)*vec2f(view.extent.xy);
}
// A short, bounded visibility query. A depth crossing must be close to the
// ray, otherwise foreground silhouettes would shadow everything behind them.
fn blocked(world:vec3f,n:vec3f)->bool{
 let delta=view.clip*vec4f(view.light.xyz,0);
 let clip=view.clip*vec4f(world,1);
 let rate=length((delta.xy-clip.xy/clip.w*delta.w)*vec2f(view.extent.xy))*0.5/clip.w;
 if(rate<0.001){return false;}
 let unit=1.0/rate;
 for(var k=1;k<=8;k++){
  let q=clip+delta*(unit*f32(k*6));
  if(q.w<=0){break;}
  let uv=pixelOf(q);
  if(any(uv<vec2f(0))||any(uv>=vec2f(view.extent.xy))){break;}
  let pos=vec2i(uv);
  let z=depthAt(pos);
  if(z>1.0){continue;}
  if(z<=q.z/q.w){continue;}
  let hit=view.inverseClip*vec4f((vec2f(pos)+0.5)/vec2f(view.extent.xy)*vec2f(2,-2)+vec2f(-1,1),z,1);
  let d=hit.xyz/hit.w-world;
  if(dot(n,d)>1.5*unit&&length(d-view.light.xyz*(unit*f32(k*6)))<unit*12.0){return true;}
 }
 return false;
}
fn currentCell(slot:u32)->u32{
 return slot+u32(view.history.y)*view.extent.z*view.extent.w;
}
// The upper half carries the projected receiver's last drawn group. An
// offset is local to a single cell, unlike the surface's shading.
// Store reflectance in free history bits above the eight-bit shade.
// This keeps material transitions out of the temporal support set.
fn receiverMaterial(flags:u32)->u32{
 return (flags&0xfffff001u)|((flags&0x70u)<<5u);
}
const shadingOnly=0x8000u;
fn receiverLight(p:vec2i,slot:u32,owner:vec2u,material:u32,shade:f32,old:vec4f)->u32{
 let fresh=u32(round(shade*255.0));
 if(view.history.x<=0||old.w<=0||old.z<0||old.z>old.w){return fresh;}
 let xy=pixelOf(old);
 if(any(xy<vec2f(0))||any(xy>=vec2f(view.extent.xy))){return fresh;}
 let cell=vec2u(xy)/vec2u(16,17);
 let source=cell.y*view.extent.z+cell.x;
 let prior=history[source+(1u-u32(view.history.y))*view.extent.z*view.extent.w];
 let prevZ=bitcast<f32>(prior.z);
 let last=f32((prior.w>>1u)&255u)/255.0;
 if(any(prior.xy!=owner)||(prior.w&0xfffffe01u)!=material||
    !(abs(prevZ-old.z/old.w)<depthTolerance(prevZ,0.025))||abs(last-shade)>=0.23){return fresh;}
 let light=u32(round(mix(shade,last,0.6)*255.0));
 let motion=abs(xy-(vec2f(p)+0.5));
 if(light<68u||any(motion>=vec2f(16,17))){return light;}
 let local=source==slot&&all(motion<=vec2f(3));
 // For a travelling sample require agreement in light as well as depth
 // and material. The row solver never sees its old position or drop cost.
 if(!local&&abs(last-shade)>0.04){return light;}
 let drawn=history[linkCell(source,true)].w&0xffff0000u;
 return light|drawn|select(shadingOnly,0u,local);
}
${localLighting}${nativePaint}
fn receiver(p:vec2i,slot:u32)->vec2u{
 let s=at(p);let key=textureLoad(owners,p,0).xy;let own=traitAt(p);
 let size=view.extent.z*view.extent.w;
 let dst=slot+u32(view.history.y)*size;
 history[dst]=vec4u(0);
 if(s.w<=0||all(s.xyz==vec3f(0))){return vec2u(0);}
 let material=receiverMaterial(own);
 // Paint may ask for denser tone. Layout still matches the surface itself.
 var toned=material;
 var sum=s.xyz*2.0;
 var count=2;
 for(var j=0;j<4;j++){
  let q=p+select(vec2i(5,0),vec2i(0,5),j>=2)*select(1,-1,j%2==1);
  let a=at(q);
  if(all(key==textureLoad(owners,q,0).xy)&&receiverMaterial(traitAt(q))==material&&continuity(s,a)){sum+=a.xyz;count++;}
 }
 let n=normalize(sum);
 var shade=clamp(0.24-dot(n,view.light.xyz)*0.85,0.0,1.0);
 // A dark diffuse surface returns less of the incident light. Preserve
 // directionality and the existing occlusion and fog response.
 // Shadows ask for the light before the paint: a painted face can be lit.
 let unlit=(material&${unlitFlag}u)!=0u;
 let level=f32((material>>9u)&7u);
 let lit=shade;let paint=level*0.08;
 shade=select(shade+(1.0-shade)*paint,level/7.0,unlit);
 var depth=0.0;var old=vec4f(0);var shadowed=false;var covered=false;var side=0u;var developed=0.0;

 // The base camera owns the first depth interval. Foreground cameras
 // must never borrow its shadow rays or reproject into its history.
 if(view.history.w>0){depth=depthAt(p);}
 if(view.history.w>0&&depth<=1.0){
  let uv=(vec2f(p)+0.5)/vec2f(view.extent.xy);
  let h=view.inverseClip*vec4f(uv*vec2f(2,-2)+vec2f(-1,1),depth,1);
  let world=h.xyz/h.w;
  if(!unlit&&view.history.z>0&&lit<0.38&&blocked(world,n)){shade=mix(0.8,1.0,paint);shadowed=true;}
  let sampled=paintOver(p,key);var over=sampled.over;
  if(any(over>vec4f(0))){
   side=sampled.side;developed=over.w;
   // The engine lights a full covering itself, but casts no shadow here.
   covered=over.w>0.99;
   if(covered){if(shadowed){over=vec4f(over.rgb*0.35,over.w);side=0u;}toned=(material&~0x70000e00u)|${programPaint}u;}
   shade=paintedShade(shade,over);
  }
  if(view.fog.x>0){
   let pathHeight=(world.y+view.eye.y)*0.5;
   let extinction=view.fog.x*exp(clamp((view.fog.y-pathHeight)*view.fog.z,-16.0,16.0));
   let optical=extinction*distance(world,view.eye.xyz);
   let air=exp(-optical);
   // The medium silhouettes receding planes even on the lit side. Keep
   // grazing density on walls, leaving horizontal paper comparatively open.
   let facing=1.0-abs(n.y);
   let scatter=smoothstep(0.02,0.18,optical)*0.32*facing;
   shade=max(scatter,shade*air*air*mix(0.22,1.0,facing));
  }
  if(lighting[0].x>0.||lighting[0].y!=0.){shade=localTone(shade,world,n,unlit||covered,developed);}
  old=view.previousClip*vec4f(world,1);
 }
 let value=receiverLight(p,slot,key,toned,shade,old);
 history[dst]=vec4u(key,bitcast<u32>(depth),toned|((value&255u)<<1u));
 return vec2u(select(0u,value|(side<<8u),count>=5),material);
}
// Compare projected coverage to the actual pinned glyph footprints.
@group(0) @binding(13) var<storage,read> evidence:array<vec2u>;
// Two transverse bins per tangent. A fragment owns its own pixel, path,
// surface, depth and accepted glyph. No tile-wide motion or glyph replay.
var<workgroup> edgeAnchor:array<atomic<u32>,4>;
var<workgroup> tracks:array<vec4u,4>;
// Per upright record: owner, contour depth and the record word itself, 0 when
// it proves nothing. Then, for each of the 17 pixel rows, the columns of two
// pixels in which this same surface drew upright ink.
var<workgroup> edgeOwner:array<vec4u,2>;
var<workgroup> ownInk:array<atomic<u32>,10>;
fn strokeSlot(i:u32,track:u32,previous:bool)->u32{
 let phase=u32(view.history.y);
 return (12u+4u*select(phase,1u-phase,previous))*view.extent.z*view.extent.w+i*4u+track;
}
fn strokePixel(slot:u32,record:vec4u)->vec2f{
 let cell=vec2u(slot%view.extent.z,slot/view.extent.z)*vec2u(16,17);
 return vec2f(cell+vec2u(record.w&15u,(record.w>>4u)&31u))+0.5;
}
fn projectStroke(pixel:vec2f,depth:f32)->vec4f{
 let uv=pixel/vec2f(view.extent.xy);
 let world=view.inverseClip*vec4f(uv*vec2f(2,-2)+vec2f(-1,1),depth,1);
 return view.previousClip*world;
}
fn fragment(mask:vec2u,track:u32)->vec2u{
 let lo=select(vec2u(0x0f0f0f0fu),vec2u(0xffffffffu,0u),track>=2u);
 return mask&select(lo,~lo,(track&1u)!=0u);
}
// Project the representative pixel before reducing the old footprint. Both
// active correspondence and missing-link reuse must keep this 17px row phase.
struct StrokeFootprint {mask:vec2u,shift:vec2i}
fn strokeFootprint(prior:vec2u,localBefore:vec2u,offset:vec2i)->StrokeFootprint{
 let after=vec2i(localBefore)+offset;
 let bin=vec2i(floor(vec2f(after)*0.5));
 let shift=vec2i(bin.x,select(bin.y,7,after.y==16))-min(vec2i(7),vec2i(localBefore)/2);
 return StrokeFootprint(shiftedFootprint(prior,shift),shift);
}
fn contourSlot(i:u32)->u32{
 return currentCell(i)+2u*view.extent.z*view.extent.w;
}
fn linkCell(slot:u32,previous:bool)->u32{
 let phase=u32(view.history.y);
 return (8u+select(phase,1u-phase,previous))*view.extent.z*view.extent.w+slot;
}
// The match already checked owner, path, depth and mask overlap. Carry
// its source column alongside the source row instead of guessing from dx.
fn motionLink(columnDelta:i32,rowDelta:i32,motion:vec2i,sourceTrack:u32)->u32{
 return 0x8000u|(sourceTrack<<13u)|(u32(abs(motion.y)>3)<<12u)|(u32(columnDelta+2)<<9u)|
  (u32(rowDelta+2)<<6u)|u32(motion.x+16);
}
fn presentStroke(slot:u32,track:u32)->bool{
 let size=view.extent.z*view.extent.w;
 let mask=history[(4u+u32(view.history.y))*size+slot];
 return (history[strokeSlot(slot,track,false)].w>>31u)!=0u&&any(fragment(select(mask.xy,mask.zw,track>=2u),track)!=vec2u(0));
}
// A valid link is a current edge match, not permission to reuse any nearby
// glyph. Resolve its exact old fragment and recheck the immutable records.
fn sourceStroke(slot:u32,track:u32,link:u32)->u32{
 let mask=history[(4u+u32(view.history.y))*view.extent.z*view.extent.w+slot];
 return linkedStroke(slot,track,link,history[strokeSlot(slot,track,false)],select(mask.xy,mask.zw,track>=2u));
}
// The current record and its own mask come from the caller, so a neighbor's
// can be the completed copy of the pass before.
fn linkedStroke(slot:u32,track:u32,link:u32,now:vec4u,mask:vec2u)->u32{
 if(view.history.x==0||(link&0x8000u)==0u||(link&0x1000u)!=0u||abs(i32(link&63u)-16)>3){return 0u;}
 let cols=view.extent.z;let size=cols*view.extent.w;
 let cell=vec2i(i32(slot%cols),i32(slot/cols))+vec2i(i32((link>>9u)&7u)-2,i32((link>>6u)&7u)-2);
 if(any(cell<vec2i(0))||any(cell>=vec2i(view.extent.zw))){return 0u;}
 let old=u32(cell.y)*cols+u32(cell.x);let lane=(link>>13u)&3u;
 let before=history[strokeSlot(old,lane,true)];
 if((track&2u)!=(lane&2u)||((now.w&before.w)&0x80000000u)==0u||any(now.xy!=before.xy)||((now.w^before.w)&0x01fffe00u)!=0u){return 0u;}
 let oldMask=history[(5u-u32(view.history.y))*size+old];
 if(all(fragment(mask,track)==vec2u(0))||all(fragment(select(oldMask.xy,oldMask.zw,lane>=2u),lane)==vec2u(0))){return 0u;}
 return old*4u+lane+1u;
}
fn priorSpelling(slot:u32,mode:u32,links:vec4u,open:bool)->vec4u{return edgeSpelling(slot,mode,links,open,2u);}
// runner: 0 or 1 = only this upright of two is drawn, 2 = every track counts.
fn edgeSpelling(slot:u32,mode:u32,links:vec4u,open:bool,runner:u32)->vec4u{
 if(view.history.x==0||open){return vec4u(0);}
 var source=0xffffffffu;
 var spelling=vec4u(0);var supported=0u;
 // Keep source identity and destination half separate. The carried vote
 // already accounts for pixel motion, region seams and current overlap.
 let votes=history[contourSlot(slot)];
 var destinations=vec2u(0);
 for(var lane=0u;lane<4u;lane++){
  if((mode==1u&&lane<2u)||(mode==2u&&lane>=2u)||(runner<2u&&lane==1u-runner)){continue;}
  let link=links[lane];
  let current=history[strokeSlot(slot,lane,false)];
  if(current.w==0u&&link==0u){continue;}
  let tag=sourceStroke(slot,lane,link);
  if(tag==0u){return vec4u(0);}
  let old=(tag-1u)/4u;
  // Two origins must not vote as one glyph pair. Their per-fragment
  // footprint votes remain available to the ordinary fit.
  if(source!=0xffffffffu&&source!=old){return vec4u(0);}
  source=old;spelling=history[linkCell(source,true)];
  let track=(tag-1u)%4u;
  let emitted=history[(3u-u32(view.history.y))*view.extent.z*view.extent.w+source][track];
  let side=(emitted>>16u)&1u;
  let glyph=emitted&65535u;
  if(glyph==0u||glyph!=spelling[side]>>16u){continue;}
  let code=(history[strokeSlot(old,track,true)].w>>25u)&63u;
  var halfMask=1u<<side;
  if(code>=17u&&code<=32u){
   let vote=votes[lane];
   halfMask=u32((vote&63u)!=0u)|(u32((vote&4032u)!=0u)<<1u);
   if(halfMask==0u){continue;}
  }else if(mode==0u&&(code==38u||code==39u||(code==42u&&(glyph==${id('|')}||glyph==${id('/')})))){
   // A run is one entry even on the right. When it becomes a half fit,
   // the matched current vertical fragment owns its destination.
   if(lane>=2u){continue;}
   halfMask=1u<<lane;
  }
  supported|=1u<<side;
  destinations[side]|=halfMask;
 }
 if(source==0xffffffffu){return vec4u(0);}
 let required=u32((spelling.x>>16u)!=0u)|(u32((spelling.y>>16u)!=0u)<<1u);
 // A split or collision has no unique predecessor. Leave it to the
 // current fit instead of duplicating a mark or filling an opening.
 if(supported!=required||any(destinations==vec2u(3))||(destinations.x&destinations.y)!=0u){return vec4u(0);}
 if(destinations.x==2u||destinations.y==1u){
  spelling=vec4u((spelling.xy&vec2u(65535u))|(spelling.yx&vec2u(0xffff0000u)),spelling.zw);
 }
 return spelling;
}
fn trackStroke(i:u32,origin:vec2i,packed:u32,path:u32,track:u32,mask:vec2u)->vec4u{
 let dst=strokeSlot(i,track,false);
 if(packed==0u||view.history.w==0||all(mask==vec2u(0))){
  history[dst]=vec4u(0);return vec4u(0);
 }
 let local=vec2u(packed&15u,(packed>>4u)&31u);
 let p=origin+vec2i(local);
 let owner=textureLoad(owners,p,0).xy;
 let z=depthAt(p);
 if(z>1.0){history[dst]=vec4u(0);return vec4u(0);}
 let record=vec4u(owner,bitcast<u32>(z),0x80000000u|(path<<9u)|(packed&511u));
 history[dst]=record;
 if(view.history.x==0){return vec4u(0);}
 let old=projectStroke(vec2f(p)+0.5,z);
 if(old.w<=0){return vec4u(0);}
 let xy=pixelOf(old);
 if(any(xy<vec2f(0))||any(xy>=vec2f(view.extent.xy))){return vec4u(0);}
 if(any(abs(xy-vec2f(p)-0.5)>vec2f(16,17))){return vec4u(0);}
 // An edge can straddle a tile seam. Search only tiles intersecting its
 // five-pixel correspondence window, always in the immutable prior plane.
 let size=view.extent.z*view.extent.w;
 let lo=vec2u(max(xy-5.5,vec2f(0)))/vec2u(16,17);
 let hi=min(vec2u(xy+4.5)/vec2u(16,17),view.extent.zw-1u);
 let motion=vec2i(round(vec2f(p)+0.5-xy));
 var best=-1.0;var result=vec4u(0);
 for(var y=lo.y;y<=hi.y;y++){
  for(var x=lo.x;x<=hi.x;x++){
   let k=y*view.extent.z+x;
   let offset=vec2i(vec2u(x*16u,y*17u))-origin+motion;
   for(var side=0u;side<2u;side++){
    let t=(track&2u)+side;
    let prev=history[strokeSlot(k,t,true)];
    if((prev.w>>31u)==0u||any(prev.xy!=owner)||((prev.w>>9u)&65535u)!=path){continue;}
    let prevZ=bitcast<f32>(prev.z);
    if(abs(prevZ-old.z/old.w)>depthTolerance(prevZ,0.012)){continue;}
    let localBefore=vec2u(prev.w&15u,(prev.w>>4u)&31u);
    let anchor=vec2u(x,y)*vec2u(16,17)+localBefore;
    let delta=abs(xy-vec2f(anchor)-0.5);
    // Sliding along a continuous stroke moves its representative pixel.
    // Compare the perpendicular distance and the supported length instead.
    let normal=select(delta.x,delta.y,t>=2u);
    if(normal>5.0){continue;}
    let prior=history[(5u-u32(view.history.y))*size+k];
    // Project in pixels first. A 17 px row changes the mask phase at
    // every vertical seam. Its final three pixels share the eighth bin.
    let footprint=strokeFootprint(fragment(select(prior.xy,prior.zw,t>=2u),t),localBefore,offset);
    let shift=footprint.shift;let moved=footprint.mask;
    let support=mask&moved;
    let hits=bits(support);
    if(hits==0){continue;}
    let quality=64.0*f32(hits)/f32(bits(mask|moved))+25.0-normal*normal;
    if(quality<=best){continue;}
    let oldWord=history[(3u-u32(view.history.y))*size+k][t]&0x7e000000u;
    let code=select((prev.w>>25u)&63u,0u,isCrossingWord(oldWord>>25u));
    var lanes=vec2u(0);
    if(code<=32u){
     let oldSide=select(0u,(prev.w>>3u)&1u,code>=17u);
     lanes=carriedLanes(code<<(6u*oldSide),shift.x,support);
    }
    let rowDelta=i32(y)-i32(i/view.extent.z);
    let link=motionLink(i32(x)-i32(i%view.extent.z),rowDelta,motion,t);
    let word=oldWord;
    best=quality;
    // Corner ownership follows the fragment without voting for an axial run.
    result=vec4u(lanes,select(0u,code,code>32u&&code<=41u)|(u32(hits)<<6u),link|word);
   }
  }
 }
 return result;
}

var<workgroup> vertical:array<atomic<u32>,2>;
var<workgroup> horizontal:array<atomic<u32>,2>;
var<workgroup> scores:array<vec3i,32>;
fn bits(m:vec2u)->i32{let v=countOneBits(m);return i32(v.x+v.y);}
fn fit(m:vec2u,seen:vec2u,near:vec2u)->i32{
 return 6*bits(m&seen)+2*bits(m&near)-4*bits(m);
}
// Does a face beside a corner reach this far as the same visible surface?
fn cornerFace(q:vec2i,owner:vec2u,n:vec3f)->bool{
 return all(textureLoad(owners,q,0).xy==owner)&&dot(at(q).xyz,n)>0.8;
}
fn cornerRoom(p:vec2i,reach:vec2i,owner:vec2u,a:vec3f,b:vec3f)->bool{
 return cornerFace(p-reach,owner,a)&&cornerFace(p+reach,owner,b);
}
// An upright corner that is drawn on a broad part keeps going where its two
// flat faces narrow to a post. Follow it a row at a time, at most four rows,
// to a place with full room. A post of its own stays two outlines.
fn cornerContinues(p:vec2i,owner:vec2u,a:vec3f,b:vec3f)->bool{
 for(var way=-17;way<=17;way+=34){
  var q=p;
  for(var row=0;row<4;row++){
   q.y+=way;var found=false;
   for(var o=0;o<3;o++){
    let x=q+vec2i(select(o,-1,o==2),0);
    if(any(x<vec2i(0))||any(x+vec2i(1,0)>=vec2i(view.extent.xy))){continue;}
    if(all(textureLoad(owners,x,0).xy==owner)&&dot(at(x).xyz,a)>0.98&&dot(at(x+vec2i(1,0)).xyz,b)>0.98){q=x;found=true;break;}
   }
   if(!found){break;}
   if(cornerRoom(q,vec2i(11,0),owner,a,b)){return true;}
  }
 }
 return false;
}
// Is the outline really over past its last own pixels, or only covered? Any
// other surface there that is not clearly behind it can hide the rest.
fn edgeOpen(origin:vec2i,own:vec4u,last:u32,step:i32)->bool{
 let columns=last&255u;if(columns==0u){return false;}
 let y=i32((last>>8u)&31u)+step;let depth=bitcast<f32>(own.z);
 for(var x=2*i32(firstTrailingBit(columns))-1;x<=2*i32(firstLeadingBit(columns))+2;x++){
  let p=origin+vec2i(x,y);
  if(any(p<vec2i(0))||any(p>=vec2i(view.extent.xy))){return false;}
  let near=contourAt(p).w;if(near==0.0){continue;}
  if(all(textureLoad(owners,p,0).xy==own.xy)){if(near-depth>stepLimit(depth)){return false;}}
  else if(depth-near<=stepLimit(near)){return false;}
 }
 return true;
}
@compute @workgroup_size(32) fn sections(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let origin=vec2i(group.xy*vec2u(16,17));
 let x=lane%16u;let h=lane/16u;
 var candidate=vec2u(0);
 var vx=0u;var hy=0u;
 // The pixels of this lane that put upright ink down, for the edge proof.
 var hitRows=0u;
 if(lane<10u){atomicStore(&ownInk[lane],0u);}
 for(var j=0u;j<8u+h;j++){
  let p=origin+vec2i(i32(x),i32(h*8u+j));
  if(any(p>=vec2i(view.extent.xy))){continue;}
  let a=contourAt(p);
  if(a.w==0.0){continue;}
  let surfaceOwner=textureLoad(owners,p,0).xy;
  for(var d=0u;d<4u;d++){
   let delta=select(vec2i(1,0),vec2i(0,1),d>=2u)*select(1,-1,(d&1u)!=0u);
   if(any(p+delta<vec2i(0))||any(p+delta>=vec2i(view.extent.xy))){continue;}
   let b=contourAt(p+delta);
   // One bit marks the break immediately to the right of a pixel.
   // The foreground also records its left boundary when sky skipped it.
   if(d<2u&&all(p<vec2i(view.extent.xy))&&
      ((d==0u&&(!continuity(a,b)||any(surfaceOwner!=textureLoad(owners,p+delta,0).xy)))||
       (d==1u&&p.x>0&&b.w==0.0))){
    let atX=u32(p.x)-d;
    atomicOr(&command[cutBase(u32(p.y))+atX/32u],1u<<(atX%32u));
   }
   // A depth step belongs to the nearer sample. An interior crease only
   // earns a second stroke when both of its planes have room for ink.
   let nearer=select(a.w>b.w*1.025,a.w-b.w>stepLimit(b.w),view.light.w>0.0);
   var boundaryHit=all(a.xyz==vec3f(0))||nearer;
   // Inverse depth is linear across one plane, so a floor seen edge-on
   // predicts its next sample. Only a departure from that is a step.
   if(boundaryHit&&b.w>0.0&&any(a.xyz!=vec3f(0))&&dot(a.xyz,b.xyz)>0.985){
    let outside=any(p-delta<vec2i(0))||any(p-delta>=vec2i(view.extent.xy));
    let c=contourAt(select(p-delta,p+2*delta,outside));
    let curvature=select(2.0*a.w-c.w-b.w,a.w-2.0*b.w+c.w,outside);
    if(c.w>0.0&&dot(a.xyz,c.xyz)>0.985&&abs(curvature)<0.8*stepLimit(a.w)){boundaryHit=false;}
   }
   var crease=false;
   if(!boundaryHit&&d%2u==0u&&b.w>0&&select(b.w<=a.w*1.025,b.w-a.w<=stepLimit(a.w),view.light.w>0.0)&&dot(a.xyz,b.xyz)<0.72&&(traitAt(p)&4u)==0u){
    let owner=textureLoad(owners,p,0).xy;
    let adjoining=textureLoad(owners,p+delta,0).xy;
    let reach=delta*select(11,8,d>=2u);
    crease=any(owner!=adjoining)||cornerRoom(p,reach,owner,a.xyz,b.xyz)||
      (d==0u&&!cornerFace(p-reach,owner,a.xyz)&&!cornerFace(p+reach,owner,b.xyz)
       &&cornerRoom(p,vec2i(7,0),owner,a.xyz,b.xyz)&&cornerContinues(p,owner,a.xyz,b.xyz));
   }
   if(boundaryHit||crease){
    let local=p-origin;
    if(all(p<vec2i(view.extent.xy))){
     let axis=d/2u;
     let mid=select(vec2i(4+i32(x/8u)*8,8),vec2i(8,4+i32(h)*8),axis!=0u);
     let dist=abs(local-mid);
     let rank=u32(145-dot(dist,dist));
     candidate[axis]=max(candidate[axis],(rank<<9u)|u32(local.y*16+local.x));
    }
    let bit=1u<<(min(3u,j/2u)*8u+x/2u);
    if(d<2u){vx|=bit;hitRows|=1u<<j;}else{hy|=bit;}
   }
  }
 }
 let base=(group.y*view.extent.z+group.x)*4u;

 if(x==0u){vx|=evidence[base][h];hy|=evidence[base+1u][h];}
 if(candidate.x!=0u){atomicMax(&edgeAnchor[x/8u],candidate.x);}
 if(candidate.y!=0u){atomicMax(&edgeAnchor[2u+h],candidate.y);}
 atomicOr(&vertical[h],vx);atomicOr(&horizontal[h],hy);workgroupBarrier();
 let v=vec2u(atomicLoad(&vertical[0]),atomicLoad(&vertical[1]));
 let line=vec2u(atomicLoad(&horizontal[0]),atomicLoad(&horizontal[1]));
 let slot=group.y*view.extent.z+group.x;
 if(lane<4u){
  let vote=evidence[view.extent.z*view.extent.w*4u+slot*2u+lane/2u][lane&1u];
  let path=select(0u,65535u-((vote>>13u)&65535u),vote!=0u);
  let point=select(atomicLoad(&edgeAnchor[lane]),vote,path!=0u);
  tracks[lane]=trackStroke(slot,origin,point,path,lane,fragment(select(v,line,lane>=2u),lane));
  // Snapshot each endpoint in its producing lane. Both sides of a
  // seam read this immutable copy while joinRuns updates spelling.
  if(lane<2u){
   let dst=view.extent.z*view.extent.w+slot*4u+lane*2u;
   let key=history[strokeSlot(slot,lane,false)];
   regions[dst]=key.xy;regions[dst+1u]=key.zw;
   // A curve word can add samples of a path that no pixel here can name.
   let sample=origin+vec2i(i32(key.w&15u),i32((key.w>>4u)&31u));
   edgeOwner[lane]=vec4u(key.xy,bitcast<u32>(contourAt(sample).w),select(0u,key.w,(key.w>>31u)!=0u&&((key.w>>9u)&65535u)==0u));
  }
 }
 workgroupBarrier();
 if((edgeOwner[0].w|edgeOwner[1].w)!=0u){
  for(var left=hitRows;left!=0u;left&=left-1u){
   let y=h*8u+firstTrailingBit(left);let p=origin+vec2i(i32(x),i32(y));
   let owner=textureLoad(owners,p,0).xy;let near=contourAt(p).w;
   for(var t=0u;t<2u;t++){
    let own=edgeOwner[t];let depth=bitcast<f32>(own.z);
    if(own.w!=0u&&all(owner==own.xy)&&abs(near-depth)<=stepLimit(max(near,depth))){atomicOr(&ownInk[5u*t+y/4u],1u<<((y%4u)*8u+x/2u));}
   }
  }
 }
 workgroupBarrier();
 if(lane!=0u){return;}
 // Clear the destination in parallel before the row dispatch.
 history[currentCell(slot)+6u*view.extent.z*view.extent.w]=vec4u(0);
 history[currentCell(slot)+20u*view.extent.z*view.extent.w]=vec4u(0);
 let links=vec4u(tracks[0].w,tracks[1].w,tracks[2].w,tracks[3].w);
 history[linkCell(slot,false)]=links&vec4u(65535u);
 // A protected opening is no continuity, not for the neighboring cells either.
 let size=view.extent.z*view.extent.w;let protectedCell=any(evidence[slot*4u+3u]!=vec2u(0));
 regions[5u*size+slot]=links.xy&vec2u(65535u);
 for(var t=0u;t<2u;t++){
  var proof=EdgeProof(vec2u(0),0u,vec2u(0));
  if(edgeOwner[t].w!=0u&&!protectedCell){proof=edgeProof(v,edgeOwner[t].w,t);}
  let ends=vec2u(select(0u,0x10000u,edgeOpen(origin,edgeOwner[t],proof.end.x,-1)),select(0u,0x20000u,edgeOpen(origin,edgeOwner[t],proof.end.y,1)));
  regions[6u*size+2u*slot+t]=proof.path;
  regions[8u*size+slot][t]=proof.facing|ends.x|ends.y;
 }
 // Keep all four votes until fitting. Each contains left, right, run,
 // overlap length and the retained curve word. The low bits become the
 // selected glyph IDs after fitting, before the native row solver.
 var votes=vec4u(0);
 for(var j=0u;j<4u;j++){
  let c=tracks[j];
  votes[j]=c.x|(c.y<<6u)|(c.z<<12u)|(links[j]&0x7e000000u);
 }
 history[contourSlot(slot)]=votes;
 // The curve scratch is free until measure(). Both ends of a seam read
 // these same immutable ports before either drawing is published.
 let ports=rowsOf(line&vec2u(0x03030303u))|(rowsOf(line&vec2u(0xc0c0c0c0u))<<8u)|
  (columns(vec2u(v.x&65535u,0))<<16u)|(columns(vec2u(v.y>>16u,0))<<24u);
 regions[slot]=vec2u(ports,line.x|line.y|v.x|v.y);
 spans[slot]=vec4u(0u,0u,receiver(origin+vec2i(8),slot));
 spans[slot+view.extent.z*view.extent.w]=vec4u(line,v);
}
// One eight-bit cross-section on each side of the native region.
// Matching boundary ports bridge a run only when both regions carry it.
fn columns(m:vec2u)->u32{
 var v=m.x|m.y;v|=v>>16u;return (v|(v>>8u))&255u;
}
fn rowsOf(m:vec2u)->u32{
 var out=0u;
 for(var i=0u;i<8u;i++){if(((m[i/4u]>>((i%4u)*8u))&255u)!=0u){out|=1u<<i;}}
 return out;
}
fn touching(a:u32,b:u32)->u32{return (a&(b|(b<<1u)|(b>>1u)))|(b&((a<<1u)|(a>>1u)));}
// Two parallel edges can each supply one port. A stroke that really joins the
// ports has ink all the way along. Count both the tolerated footprint and
// the exact directional samples in the same walk.
fn traced(m:vec2u,ink:vec2u,a:i32,b:i32,down:bool)->vec2i{
 var hits=vec2i(0);
 for(var k=0;k<8;k++){
  let side=u32((a*(7-k)+b*k+3)/7);
  let q=select(vec2u(u32(k),side),vec2u(side,u32(k)),down);
  let bit=(q.y%4u)*8u+q.x;
  hits+=vec2i((vec2u(m[q.y/4u],ink[q.y/4u])>>vec2u(bit))&vec2u(1));
 }
 return hits;
}
// Several lines can share both ports. Follow one that is really there: straight
// across where the ports agree, since dense ink supports any slant, then between
// their middles, their first ends and their last. z = samples hit.
// Ports reach one sample past their stroke, so the level line is the shared
// position holding the most ink of its own direction, at least half a cell.
// A port can hold several strokes. This is the unbroken one through bit c.
fn stroke(a:u32,c:u32)->u32{
 if(((a>>c)&1u)==0u){return 0u;}
 let under=~a&((1u<<c)-1u);
 let lo=select(0u,firstLeadingBit(under)+1u,under!=0u);
 return a&((1u<<(c+firstTrailingBit(~a>>c)))-1u)&~((1u<<lo)-1u);
}
// w = width of the wider of the two strokes it joins.
fn follow(m:vec2u,ink:vec2u,a:u32,b:u32,down:bool)->vec4i{
 var best=vec4i(centre(a),centre(b),0,8);
 if(a==0u||b==0u){return best;}
 var direct=0;var flat=0u;var most=3u;
 for(var j=0u;j<8u;j++){
  if(((a&b)&(1u<<j))==0u){continue;}
  let line=select((ink[j/4u]>>((j%4u)*8u))&255u,rowsOf(ink&vec2u(0x01010101u<<j)),down);
  if(countOneBits(line)>most){most=countOneBits(line);flat=j;}
 }
 for(var k=select(0,-1,most>3u);k<3;k++){
  var c=vec2i(centre(a),centre(b));
  if(k== -1){c=vec2i(i32(flat));}
  if(k==1){c=vec2i(vec2u(firstTrailingBit(a),firstTrailingBit(b)));}
  if(k==2){c=vec2i(vec2u(firstLeadingBit(a),firstLeadingBit(b)));}
  let from1=stroke(a,u32(c.x));let to1=stroke(b,u32(c.y));
  if(from1==0u||to1==0u){continue;}
  if(k>0){c=vec2i(centre(from1),centre(to1));}
  let hits=traced(m,ink,c.x,c.y,down);
  // A crossing can support every path in the dilated mask. Break ties
  // with samples on the candidate itself, keeping a true level on ties.
  if(hits.x>best.z||(hits.x==best.z&&hits.y>direct)){
   best=vec4i(c,hits.x,i32(max(countOneBits(from1),countOneBits(to1))));
   direct=hits.y;
  }
  // With one contiguous band per port, the first and last endpoints
  // both recenter on the chord just scored. A split port still needs both.
  if(direct==8||(k==0&&from1==a&&to1==b)){break;}
 }
 return best;
}
${uprightEdges(indices.get('|'))}
fn centre(m:u32)->i32{return i32(firstLeadingBit(m)+firstTrailingBit(m))/2;}
// A split stroke and an interior stroke use the same native widths.
fn leanLimits(previous:u32)->vec2i{
 return vec2i(select(select(-1,0,previous==39u),-2,previous==38u),
              select(select(3,2,previous==40u),4,previous==38u));
}
// Recover the other end of a chord crossing a vertical region seam.
// Coordinates stay relative to the owner, including the part outside it.
// Read only the immutable ports and directional samples from sections().
fn seamChord(cell:vec2u,left:bool,top:bool,endX:i32,verticalMask:vec2u)->vec3i{
 let extent=view.extent.zw;
 if((left&&cell.x==0u)||(!left&&cell.x+1u>=extent.x)){return vec3i(0);}
 let other=cell.y*extent.x+cell.x+select(1u,0xffffffffu,left);
 if(any(evidence[other*4u+3u]!=vec2u(0))){return vec3i(0);}
 let ports=regions[other].x;
 let far=(ports>>select(16u,24u,top))&255u;
 if(far==0u||countOneBits(far)>3u){return vec3i(0);}
 // Require both endpoint tracks to describe the same visible surface.
 let here=cell.y*extent.x+cell.x;
 let a=u32(endX)/4u;let b=u32(centre(far))/4u;
 let size=extent.x*extent.y;
 let first=size+here*4u+a*2u;let second=size+other*4u+b*2u;
 let src=regions[first+1u];let dst=regions[second+1u];
 if((src.y&dst.y&0x80000000u)==0u||((src.y^dst.y)&0x01fffe00u)!=0u){return vec3i(0);}
 if(any(regions[first]!=regions[second])){return vec3i(0);}
 let za=bitcast<f32>(src.x);let zb=bitcast<f32>(dst.x);
 if(abs(za-zb)>0.025*max(abs(za),abs(zb))){return vec3i(0);}
 let x=centre(far)+select(8,-8,left);
 let start=select(x,endX,top);let finish=select(endX,x,top);
 let otherMask=spans[extent.x*extent.y+other].zw;
 var hits=0;var sides=0u;
 for(var k=0;k<8;k++){
  let column=(start*(7-k)+finish*k+59)/7-8;
  let outside=column<0||column>7;
  // Read the row across both cells, so the tolerance does not stop at their seam.
  let own=(verticalMask[u32(k)/4u]>>u32((k%4)*8))&255u;let next=(otherMask[u32(k)/4u]>>u32((k%4)*8))&255u;
  let wide=select(own|(next<<8u),next|(own<<8u),left)<<1u;
  let bin=u32(column+select(1,9,left));
  if((wide&(7u<<(bin-1u)))!=0u){
   hits++;sides|=select(1u,2u,outside);
  }
 }
 return vec3i(start,finish,select(0,1,hits>=7&&sides==3u));
}
// At the level/slant boundary, wait through brief fitting noise, then obey
// persistent geometry. The age is reset as soon as the exact rule agrees.
fn heldSlope(dy:i32,last:vec4u)->vec3u{
 let drawn=last.x>>16u;
 let wasLevel=drawn==${id('─')}||drawn==${id('￣')}||drawn==${id('＿')};
 let wasSlant=drawn==${id('／')}||drawn==${id('＼')};
 let age=(last.z>>22u)&7u;
 if(((wasLevel&&abs(dy)==4)||(wasSlant&&abs(dy)==3))&&age<6u){return vec3u(u32(wasLevel),age+1u,0u);}
 return vec3u(u32(abs(dy)<=3),0u,u32(age>=6u));
}
${materialTone(id)}
${surfaceMarks(id('-'), id('ﾞ'))}
`;
