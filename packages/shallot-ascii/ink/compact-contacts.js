import { closedRoundFlag } from '../surface/radial-source.js';
import { rowRadius } from './native-row-layout.js';
// A crown can replace two conflicting turns only if both are currently
// exposed. Row admission must still find the second independent word.
// The 16px arc and flanks are existing contour roles. For the one-row
// contact their exact three native advances travel as one atomic word.
export const compactContacts = `
const candidateCrown=0x8000u;
// Authored paths share their mesh owner but are not shell samples. Their
// raster pass also leaves depth unchanged, so owner and depth alone cannot
// prove either member or empty paper for this construction.
fn roundPixel(p:vec2i,key:vec2u)->bool{
 if(!formPixel(p,key)){return false;}
 return (traitAt(p)&${closedRoundFlag | 15}u)==${closedRoundFlag}u;
}
fn roundEnd(p:vec2i,step:vec2i,key:vec2u)->bool{
 return roundPixel(p,key)&&exposedEnd(p,step,key);
}
fn crownContact(x:i32,row:u32,key:vec2u)->vec2u{
 let y=i32(row)*17;
 let none=vec2u(0);
 // Locate both ends on this column. The curve's elected tangent may be
 // one pixel to either side, where the handoff occurs on a different row.
 let seed=vec2i(x,y+7);
 if(!roundPixel(seed,key)){return none;}
 var reach=vec2i(0);
 for(var k=8;k>0;k/=2){
  if(roundPixel(seed-vec2i(0,reach.x+k),key)){reach.x+=k;}
  if(roundPixel(seed+vec2i(0,reach.y+k),key)){reach.y+=k;}
 }
 let top=seed.y-reach.x;let bottom=seed.y+reach.y;
 if(abs(top-y)>2||bottom<y+5||bottom>=y+14||view.history.w>1.0){return none;}
 let north=vec2i(x,top);
 let near=vec2i(x,bottom+1);
 let ey=vec2i(0,1);
 if(!roundEnd(north,-ey,key)||!roundPixel(near-ey,key)){return none;}
 let receiver=faceOf(near);
 let z=at(near).w;
 // Same source geometry and distinct instances at this cut. Reject a
 // distant occluder outside the existing visible chord depth tolerance.
 if(!roundPixel(near,receiver.xy)||receiver.x!=key.x||receiver.y==key.y||(receiver.z&${closedRoundFlag | 15}u)!=${closedRoundFlag}u||
  depthAt(near)<=depthAt(near-ey)||abs(z-at(near-ey).w)>=0.065*z){return none;}
 let width=i32(wordWidth(crownWord));
 let shoulder=i32(wordWidth(openFlank));
 if(1+horizontalExtent(seed,false,width)+horizontalExtent(seed,true,width)<width-2*shoulder){return none;}
 var edge=vec2i(0);
 for(var side=0;side<2;side++){
  let dx=select(-1,1,side==1);
  // Support the turn on both sides; a slant or a narrow pin has no crown.
  let q=north+vec2i(shoulder*dx,0);
  var cap=false;
  for(var k=-1;k<=3;k++){
   if(roundEnd(q+ey*k,-ey,key)){cap=true;break;}
  }
  if(!cap){return none;}
  let s=near+vec2i(3*dx,0);
  var joined=false;
  for(var k=-2;k<=3;k++){
   let p=s+ey*k;
   if(roundPixel(p-ey,key)&&roundPixel(p,receiver.xy)&&depthAt(p)>depthAt(p-ey)){joined=true;break;}
  }
  if(!joined){return none;}
  // Walk to exposed sides. Every pixel across the handoff belongs to
  // these same two members. Never bridge a gap, a crop or a third owner.
  for(var k=1;k<=width;k++){
   let p=near+vec2i(k*dx,2);
   if(any(p<vec2i(0))||any(p>=vec2i(view.extent.xy))){return none;}
   let source=faceOf(p);
   if((source.z&2u)!=0u){return none;}
   if(all(source.xy==key)||all(source.xy==receiver.xy)){
    if(!roundPixel(p,source.xy)){return none;}
    continue;
   }
   if(depthAt(p)>=depthAt(p-vec2i(dx,0))){return none;}
   edge[side]=p.x-dx;break;
  }
 }
 let sample=u32(near.y+2)-row*17u;
 let l=font[font[wordStart(openFlank)+2u]*20u+1u+sample];
 let r=font[font[wordStart(closeFlank)+2u]*20u+1u+sample];
 if(l==0u||r==0u){return none;}
 let fromLeft=edge.x-i32(firstTrailingBit(l))+8;
 let fromRight=edge.y-i32(firstLeadingBit(r))+8-width+shoulder;
 let start=(fromLeft+fromRight+1)/2;
 if(start<0||start+width>i32(view.extent.x)||abs(x-start-width/2)>2||
   abs(fromLeft-start)>2||abs(fromRight-start)>2){return none;}
 // Admission and settling can choose different legal native pens.
 // Prove the entire transported word, including all interior paper, at
 // every such position. A visible opening or a third foreground owner
 // releases both original turns before either word is suppressed.
 let travel=${rowRadius};
 let first=start-travel;let last=start+width+travel;
 if(first<0||last>i32(view.extent.x)){return none;}
 let behind=min(depthAt(north),depthAt(near-ey));
 let base=wordStart(crownWord);
 let rows=font[font[base+2u]*20u+18u]|font[font[base+3u]*20u+18u]|font[font[base+4u]*20u+18u];
 for(var mask=rows;mask!=0u;mask&=mask-1u){
  let line=y+i32(firstTrailingBit(mask));
  if(line<0||line>=i32(view.extent.y)){return none;}
  var entered=false;var leftForm=false;
  for(var xx=first;xx<last;xx++){
   let p=vec2i(xx,line);
   let source=faceOf(p);
   if((source.z&2u)!=0u){return none;}
   if(all(source.xy==key)||all(source.xy==receiver.xy)){
    if(!roundPixel(p,source.xy)){return none;}
    if(leftForm){return none;}
    entered=true;
   }else{
    if(depthAt(p)>=behind){return none;}
    leftForm=entered;
   }
  }
 }
 // Spare rank bits hold the row-relative contact. The empty centre
 // keeps word ID zero; its upper half carries the proposed native pen.
 return vec2u(candidateCrown|(u32(near.y-y)<<11u),u32(start)<<16u);
}
`;
export const contactAdmission = `
fn singleFlanks(parts:vec4u)->bool{
 if(((parts.x>>16u)&7u)!=1u){return false;}
 let pair=vec2u(parts.y,parts.w)&vec2u(63u);
 return all(pair==vec2u(openFlank,closeFlank))||all(pair==wideFlanks);
}
fn contactWord(row:u32,key:vec2u,own:vec4u,peer:vec4u,other:vec2u,pen:u32)->vec2u{
 let first=(own.y&candidateCrown)!=0u;
 if(!first&&(peer.y&candidateCrown)==0u){return vec2u(0);}
 let upper=select(peer,own,first);
 let receiver=select(key,other,first);
 let near=vec2i(i32(((upper.y>>16u)+(upper.x&65535u))/2u),i32(row*17u+((upper.y>>11u)&15u)));
 if(!roundPixel(near,receiver)){return vec2u(0);}
 let a=vec2i(i32(own.y>>16u),i32(own.x&65535u)-1);
 let b=vec2i(i32(peer.y>>16u),i32(peer.x&65535u)-1);
 let shoulder=i32(wordWidth(openFlank));
 if(min(a.y,b.y)<=max(a.x,b.x)||max(abs(a.x-b.x),abs(a.y-b.y))>shoulder){return vec2u(0);}
 let start=upper.z>>16u;
 if(start<pen){return vec2u(0);}
 let gap=start-pen;
 let base=select(pen+(gap/11u)*11u+((gap%11u+2u)/5u)*5u,start,nativeGap(gap));
 // The visibility proof spans goal ± rowRadius. Require exactly the
 // production lattice centre, even when the provisional pen is rounded.
 if(layoutCentre(start,base)!=start){return vec2u(0);}
 let end=u32(max(a.y,b.y)+1);
 if(base+wordWidth(crownWord)>min(end+3u,view.extent.x)||abs(i32(base)-i32(start))>2){return vec2u(0);}
 return vec2u(start,end);
}
`;
