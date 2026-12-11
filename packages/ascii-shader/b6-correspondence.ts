import {B2_FORMS} from './b2-cull-lod.ts';
/** G4 B6 correspondence: held spans keep their spelling. A spelling keys by (feature id, anchor parameter): the A2
 * chain of the face under the line, its source height in glyph-wide cells, the sides the form ends on there. Off a
 * chain, with no readable height (the A1 raster) and for the kind vote: (form slot, mesh face); with no face field:
 * the start's world cell. The store follows B2's form keys: per slot [key, held value]. A fresh lookup close to the held
 * one (a fixed tolerance, never a search) keeps the held one; a far one replaces it.
 * A line's kind (shallow or steep) is ONE decision per (form, face, diagonal sense), made from the frame
 * before: per slot [kind, sure votes, all votes]. Every pixel of the line reads the same held kind and
 * only adds its vote, so a static edge never changes kind along itself or between frames. */
export const B6_AT=B2_FORMS*6,B6_SLOTS=1<<18,B6_KINDS=1<<16,B6_KINDS_AT=B6_AT+B6_SLOTS*2,B6_BYTES=B6_SLOTS*8+B6_KINDS*12;
export const b6Wgsl=/* wgsl */`
fn b6Key(a:vec2f,form:u32,tag:u32)->u32{
 let q=at(i32(a.x),i32(a.y));let d=textureLoad(depthField,q,0).x;if(d<=0.0){return 0u;}
 let face=textureLoad(faceField,q,0);let on=face.x<0xfffffffeu;let chain=partAt(q)>>8u;
 if(on&&(chain==0u||tag>6u||face.y==0xffffffffu)){return ((form*0x9e3779b1u)^((face.x&0x0fffffffu)*0x85ebca77u)^(tag*0x165667b1u))|1u;}
 let c=vec2f(q)+vec2f(.5);let w=d10Unproject(c,d,extent(),p.worldFromClip);
 let s=exp2(round(log2(max(distance(d10Unproject(c+vec2f(12.0*f32(p.field.x)/p.rect.z,0.0),d,extent(),p.worldFromClip),w),1e-6))));
 if(on){
  let o=textureLoad(ownerField,q,0).xy;var side=0u;
  for(var k=0;k<4;k++){if(any(textureLoad(ownerField,at(i32(a.x)+(k%2*8-4)*(1-k/2),i32(a.y)+(k%2*8-4)*(k/2)),0).xy!=o)){side|=1u<<u32(k);}}
  return ((form*0x9e3779b1u)^(chain*0x85ebca77u)^(u32(i32(floor(bitcast<f32>(face.y)/s)))*0xc2b2ae3du)^((tag+8u*side)*0x165667b1u))|1u;
 }
 let g=vec3i(floor(w/s));
 return ((form*0x9e3779b1u)^(u32(g.x)*0x85ebca77u)^(u32(g.y)*0xc2b2ae3du)^(u32(g.z)*0x27d4eb2fu)^(tag*0x165667b1u))|1u;
}
fn b6Held(key:u32)->u32{let at=${B6_AT}u+(key%${B6_SLOTS}u)*2u;if(key==0u||atomicLoad(&b2Held[at])!=key){return 0xffffffffu;}return atomicLoad(&b2Held[at+1u]);}
fn b6Keep(key:u32,v:u32)->u32{if(key!=0u){let at=${B6_AT}u+(key%${B6_SLOTS}u)*2u;atomicStore(&b2Held[at],key);atomicStore(&b2Held[at+1u],v);}return v;}
// Steep from 37.6 degrees off the row (between the common 30 and 45 degree edges). The held kind changes only on
// sure votes (under 33.4 or over 42 degrees); a new line's first frame goes by each pixel's own angle.
fn b6Kind(key:u32,turn:f32)->bool{
 if(key==0u){return turn>.61;}let at=${B6_KINDS_AT}u+(key%${B6_KINDS}u)*3u;
 if(turn>.67){atomicAdd(&b2Held[at+1u],1u);}else if(turn<.55){atomicAdd(&b2Held[at+1u],0xffffffffu);}
 atomicAdd(&b2Held[at+2u],select(0xffffffffu,1u,turn>.61));
 let kind=atomicLoad(&b2Held[at]);if(kind==0u){return turn>.61;}return kind==2u;
}
@compute @workgroup_size(64) fn roll(@builtin(global_invocation_id) id:vec3u){
 if(id.x>=${B6_KINDS}u){return;}let at=${B6_KINDS_AT}u+id.x*3u;
 let sure=bitcast<i32>(atomicExchange(&b2Held[at+1u],0u));let each=bitcast<i32>(atomicExchange(&b2Held[at+2u],0u));
 if(sure!=0){atomicStore(&b2Held[at],select(1u,2u,sure>0));}else if(each!=0&&atomicLoad(&b2Held[at])==0u){atomicStore(&b2Held[at],select(1u,2u,each>0));}
}`;
