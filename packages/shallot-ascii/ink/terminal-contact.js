import { rowRadius } from './native-row-layout.js';
import { boxFlag } from '../surface/radial-source.js';
// sh-mech55-knuckle-crease uses ┴ for a post terminating on a shared base.
// Test that entire relationship in the current projected source before
// admitting either part. A horizontal edge alone cannot qualify.
// Keep the upright through the joint as the projected tips rise. The two
// raised rules and the turning tick are a new compact spelling in the
// same font. Its 16px advance keeps the same admission footprint as ┴.
export const shortPost = "⁻ˈ⁻'";
export const terminalContact = (glyph, word, tip) => `
const shortPostWord=${word};
const shortPostBit=0x10000u;
const turnBit=0x20000u;
const turnGlyph=${tip};
const paper=5u;
const footGlyph=${glyph};
const boxMask=${boxFlag | 15}u;
const boxShell=${boxFlag}u;
fn inTerminalView(p:vec2i)->bool{return all(p>=vec2i(0))&&all(p<vec2i(view.extent.xy));}
fn faceAt(p:vec2i,key:vec2u)->bool{
 if(!inTerminalView(p)){return false;}
 return all(textureLoad(owners,p,0).xy==key)&&(traitAt(p)&boxMask)==boxShell&&at(p).w>0.0;
}
fn receives(q:vec2i,owner:vec3u,normal:vec3f)->bool{
 if(!inTerminalView(q)){return false;}
 let sample=at(q);
 return all(faceOf(q)==owner)&&sample.w>0.0&&dot(sample.xyz,normal)>=0.999;
}
// Extrapolate the two measured depth planes to their common edge. A
// foreground cover and a hanging box are both discontinuities, not joints.
fn floorIntersection(q:vec2i,shoulder:bool,key:vec2u)->f32{
 let ey=vec2i(0,1);
 let face=depthAt(q);let ground=depthAt(q+ey);
 // At a projected corner the sample above can belong to the other
 // facet. Take the same affine derivative one column inside this face.
 var top=q;
 let normal=at(q).xyz;
 if(!faceAt(q-ey,key)||dot(normal,at(q-ey).xyz)<0.999){
  var found=false;
  for(var dx=-1;dx<=1;dx+=2){
   let p=q+vec2i(dx,0);
   if(!faceAt(p,key)||!faceAt(p-ey,key)){continue;}
   if(min(dot(normal,at(p).xyz),dot(normal,at(p-ey).xyz))<0.999){continue;}
   top=p;found=true;break;
  }
  if(!found){return -1.;}
 }
 let dzFace=depthAt(top)-depthAt(top-ey);
 let dzGround=depthAt(q+2*ey)-ground;
 let rise=dzGround-dzFace;
 let eps=1.e-5*max(face,ground);
 if(rise<=0.0||face<ground-dzGround-eps||face+dzFace>ground+select(0.,rise,shoulder)+eps){return -1.;}
 return max(0.,(face-ground+dzGround)/rise);
}
// Same binning as sections, covering the two adjacent cells of this
// native word. Keep the actual bottom samples of both certified members.
fn contactBin(q:vec2i,base:vec2i)->vec4u{
 let p=q-base;var ink=vec4u(0);
 if(all(p>=vec2i(0))&&p.x<32&&p.y<16){
  ink[2*(p.x/16)+p.y/8]=1u<<u32((p.y%8)/2*8+(p.x%16)/2);
 }
 return ink;
}
// An upper-row return of a second, rounded body can vote with a low foot
// for one level spanning empty paper. Retain its actual left turn as a
// separate native demand. Every extra bin has to be accounted for.
fn exposedTurn(pen:vec2i,body:vec2u,receiver:vec3u,normal:vec3f,base:vec2i)->vec3u{
 let ey=vec2i(0,1);
 let tip=pen+vec2i(3,0);
 if(!inTerminalView(pen+vec2i(i32(font[turnGlyph*20u])-1,1))){return vec3u(0);}
 let owner=textureLoad(owners,tip,0).xy;
 if(all(owner==body)||!roundPixel(tip,owner)){return vec3u(0);}
 var cover=vec4u(0);
 var edge=false;
 for(var i=-i32(paper);i<=5;i++){
  let p=pen+vec2i(i,0);
  if(!roundPixel(p,owner)){
   if(edge||i>2||!receives(p,receiver,normal)||!receives(p+ey,receiver,normal)){return vec3u(0);}
   continue;
  }
  if(!edge&&i<1){return vec3u(0);}
  edge=true;
  if(!roundPixel(p-ey,owner)||!roundPixel(p-2*ey,owner)){return vec3u(0);}
  if(!receives(p+ey,receiver,normal)&&!(roundPixel(p+ey,owner)&&receives(p+2*ey,receiver,normal))){return vec3u(0);}
  cover|=contactBin(p,base);
 }
 return vec3u(cover.zw,1u);
}
fn terminalFoot(p:vec2i,key:vec2u)->vec2u{
 let y=p.y-2;
 let ex=vec2i(1,0);
 let wide=i32(font[footGlyph*20u]);
 let lip=wide/4;
 if(y<9||y+11>=i32(view.extent.y)||p.x<wide||p.x+wide>=i32(view.extent.x)||view.history.w>1.0){return vec2u(0);}
 let a=at(p-2*ex);let b=at(p);
 if(abs(dot(a.xyz,b.xyz))>0.01){return vec2u(0);}
 let x=p.x-select(0,1,dot(at(p-ex).xyz,b.xyz)>0.999);
 let stem=firstTrailingBit(font[footGlyph*20u+1u])-8u;
 var minimum=x;var maximum=x;
 // Both planes must meet on this row. The upright follows the same
 // two visible faces all the way to the lower exposed contact.
 var bottom=y;
 for(var r=y;r<=y+9;r++){
  let q=vec2i(x,r);
  if(!faceAt(q-ex,key)&&!faceAt(q,key)){break;}
  let turn=q+ex*select(select(0,-1,dot(at(q-ex).xyz,b.xyz)>0.999),1,dot(at(q).xyz,a.xyz)>0.999);
  if(!faceAt(turn-ex,key)||!faceAt(turn,key)){break;}
  if(dot(a.xyz,at(turn-ex).xyz)<0.999||dot(b.xyz,at(turn).xyz)<0.999){return vec2u(0);}
  minimum=min(minimum,turn.x);maximum=max(maximum,turn.x);
  bottom=r+1;
 }
 if(bottom<y+5||bottom>y+9){return vec2u(0);}
 let raised=bottom<y+7;
 let level=select(5,3,raised);
 let cross=vec2i(x,y+level);
 let axis=x+select(select(0,-1,dot(at(cross-ex).xyz,b.xyz)>0.999),1,dot(at(cross).xyz,a.xyz)>0.999);
 let left=axis-1-horizontalExtent(vec2i(axis-1,y+level),false,wide);
 let right=axis+horizontalExtent(vec2i(axis,y+level),true,wide);
 let targets=vec3i(left,x-1-i32(stem),right-wide+1);
 // The compact word turns upward at pixel 13, its post is at 6.
 let start=select((targets.x+targets.y+targets.z+1)/3,right-13,raised);
 if(left>=x-1||right<=x||start<lip||start+wide+lip>i32(view.extent.x)){return vec2u(0);}
 if(raised){
  if(left<start||left>start+1){return vec2u(0);}
 }else if(any(abs(targets-vec3i(start))>vec3i(2))){return vec2u(0);}
 let post=f32(start+select(i32(stem),6,raised))+.5;
 if(max(abs(post-f32(minimum)),abs(post-f32(maximum)))>2.){return vec2u(0);}
 // The post must terminate on a receiving plane orthogonal to both faces.
 let landing=vec2i(x,y+11);
 let ey=vec2i(0,1);
 let floorOwner=faceOf(landing);
 let plane=at(landing);
 let floorClass=floorOwner.z&boxMask;
 if(plane.w<=0.0||all(floorOwner.xy==key)||(floorClass!=0u&&floorClass!=boxShell)||
  max(abs(dot(plane.xyz,a.xyz)),abs(dot(plane.xyz,b.xyz)))>0.01){return vec2u(0);}
 // Require real contact with the preceding repeated member; the start
 // of a floor, a seam, or a freestanding wall is not a repeated step.
 let base=vec2i(start/16*16,y);
 var ink=vec4u(0);
 var neighbors=0;
 for(var side=0;side<2;side++){
  let edge=select(left,right,side==1);
  let step=select(-ex,ex,side==1);
  // Perspective can move the visible side inward by one sample before
  // the floor. Its last tip belongs to this face only if that face
  // continues immediately inside the step, above the same receiver.
  let normal=select(a.xyz,b.xyz,side==1);
  for(var j=0;j<level;j++){
   let tip=vec2i(edge,y+j)+step;
   if(faceAt(tip,key)&&dot(at(tip).xyz,normal)>0.999&&
    faceAt(tip-step,key)&&faceAt(tip-step+ey,key)&&
    dot(at(tip-step+ey).xyz,normal)>0.999&&receives(tip+ey,floorOwner,plane.xyz)){
    ink|=contactBin(tip,base);
   }
  }
  var sibling=vec2u(0);var touches=0;
  for(var k=-3;k<=5;k++){
   var q=vec2i(edge,y-k);
   if(!faceAt(q,key)){q-=step;}
   else if(faceAt(q+step,key)){q+=step;}
   if(!faceAt(q,key)){break;}
   if(!inTerminalView(q+step)){return vec2u(0);}
   let other=faceOf(q+step);
   if(touches==0&&receives(q+step,floorOwner,plane.xyz)){continue;}
   if((other.z&boxMask)!=boxShell||other.x!=key.x||other.y==key.y){break;}
   if(touches==0){
    sibling=other.xy;
    // Follow the exposed lip across the shared contact. One isolated
    // depth transition cannot disambiguate a hanging sibling.
    var touch=q;
    for(var j=0;j<lip;j++){
     touch+=step;
     if(faceAt(touch+ey,sibling)){touch+=ey;}
     else if(!faceAt(touch,sibling)){touch-=ey;}
     if(!faceAt(touch,sibling)||!faceAt(touch-ey,sibling)||
      !receives(touch+ey,floorOwner,plane.xyz)||!receives(touch+2*ey,floorOwner,plane.xyz)){return vec2u(0);}
     if(floorIntersection(touch,false,sibling)<0.){return vec2u(0);}
     ink|=contactBin(touch,base);
    }
   }
   if(any(other.xy!=sibling)||at(q+step).w>=at(q).w){break;}
   touches++;
  }
  if(touches>=3){neighbors++;}
 }
 if(neighbors!=1){return vec2u(0);}
 // The post occupies every row before the sill, whose complete ink
 // must fit the real return in both directions, including both tips.
 var heights=vec3f(0);
 for(var col=min(start,left);col<=max(start+wide-1,right);col++){
  let inside=col>=left&&col<=right;
  if(!inside){
   for(var r=select(7,3,raised);r<=7;r++){
    if(!receives(vec2i(col,y+r),floorOwner,plane.xyz)){return vec2u(0);}
   }
   continue;
  }
  var last=y-1;var lastSlope=0.;var lastFacet=0u;var adjacent=false;
  for(var r=y;r<=y+11;r++){
   let q=vec2i(col,r);
   if(faceAt(q,key)){
    if(r!=last+1&&(last>=y||(col!=left&&col!=right))){return vec2u(0);}
    // Ownership alone cannot distinguish an inset ledge or an
    // independent face of this instance in the span of a short post.
    // Each side is planar. Its screen depth is affine along a column.
    if(raised){
     let n=at(q).xyz;
     let isA=dot(n,a.xyz)>=0.999;let isB=dot(n,b.xyz)>=0.999;
     if((!isA&&col<minimum)||(!isB&&col>=maximum)||(!isA&&!isB)){return vec2u(0);}
     let facet=select(1u,2u,isB);
     if(facet==lastFacet){
      let slope=depthAt(q)-depthAt(q-ey);
      if(adjacent&&abs(slope-lastSlope)>1.e-5*depthAt(q)){return vec2u(0);}
      lastSlope=slope;
     }
     adjacent=facet==lastFacet;lastFacet=facet;
    }
    last=r;
   }else{
    if(!receives(q,floorOwner,plane.xyz)){return vec2u(0);}
   }
  }
  {
   if(last<y+level||last>y+9){return vec2u(0);}
   // Both sides must actually meet the receiving plane. Screen depth
   // interpolates affinely across a plane; an overlap is not contact.
   let q=vec2i(col,last);
   // The perspective silhouette may step inward one sample before the floor.
   let shoulder=(col==left||col==right)&&faceAt(q+ey+ex*select(-1,1,col==left),key);
   let meet=floorIntersection(q,shoulder,key);
   if(meet<0.){return vec2u(0);}
   ink|=contactBin(q,base);
   let height=f32(last-y)+0.5+meet;
   if(raised){
    // Every supported return column has ink at 5.5 or in the next
    // column. Conversely, certify both free tips and the post foot.
    let dx=col-start;
    let gap=select(0.,1.,dx==4||dx==5||dx==7||dx==12||(col==left&&dx==1));
    if(gap+(height-5.5)*(height-5.5)>4.){return vec2u(0);}
    if(dx==6&&abs(height-7.5)>2.){return vec2u(0);}
    if(col==right){
     let tip=max(abs(height-3.5),abs(height-4.5));
     if(1.+tip*tip>4.){return vec2u(0);}
    }
   }else{
    let gap=select(select(0,start+wide-1-right,col==right),start-left,col==left);
    let delta=vec2f(f32(gap),height-7.5);
    if(dot(delta,delta)>4.){return vec2u(0);}
   }
   if(col==left){heights.x=height;}
   if(col==x){heights.y=height;}
   if(col==right){heights.z=height;}
  }
 }
 if(abs(heights.x-heights.z)>2.0||abs(heights.y-heights.x)*2.0>f32(x-left)||
   abs(heights.z-heights.y)*2.0>f32(right-x)){return vec2u(0);}
 // Publish the actual, uninterrupted landing columns with the pen.
 let slot=u32(base.y/17)*view.extent.z+u32(base.x/16);
 let masks=(4u+u32(view.history.y))*view.extent.z*view.extent.w+slot;
 var extra=u32(any((history[masks].zw&~ink.xy)!=vec2u(0)));
 var shape=select(0u,shortPostBit,raised);
 var rest=vec2u(0);
 if(start!=base.x){rest=history[masks+1u].zw&~ink.zw;}
 // Resolve the turn even when it has just crossed the cell seam. It
 // still belongs to the rounded body on the same current receiver.
 if(raised){
  let tip=exposedTurn(vec2i(start+wide+i32(paper),y),key,floorOwner,plane.xyz,base);
  if(tip.z!=0u&&all((rest&~tip.xy)==vec2u(0))){shape|=turnBit;rest=vec2u(0);}
 }
 if(any(rest!=vec2u(0))){extra|=2u;}
 return vec2u(u32(start+1)|shape,u32(left)|(u32(right-left)<<16u)|(extra<<24u));
}
`;
export const terminalAdmission = (wide, top, low) => `
// Horizontal fits in the claimed cells may be an alias of this foot.
// Preserve any independent upright, slant, curve, or competing terminal.
fn loneLevel(part:vec2u)->bool{
 let g=part.x&65535u;
 return part.y==0u&&(g==0u||g==${wide}||g==${top}||g==${low});
}
// A second edge of the same shell can live in this very cell. Require
// the live anchor and its actual mask bit on the certified bottom run,
// immediately above the exact receiver proved by terminalFoot.
fn terminalStroke(slot:u32,t:u32,key:vec2u,span:u32,raised:bool)->bool{
 let anchor=history[strokeSlot(slot,t,false)];
 if(any(anchor.xy!=key)||(anchor.w&0x01fffe00u)!=0u){return false;}
 let hit=vec2i(strokePixel(slot,anchor));
 let first=i32(span&65535u);let last=first+i32((span>>16u)&255u);
 if(hit.x<first||hit.x>last||!faceAt(hit,key)){return false;}
 let row=i32(slot/view.extent.z)*17;
 let y=hit.y-row;
 if(y<select(5,3,raised)||y>9||t!=2u+u32(y/8)){return false;}
 let mask=history[(4u+u32(view.history.y))*view.extent.z*view.extent.w+slot][t];
 let bit=1u<<(u32((y%8)/2)*8u+u32(hit.x%16)/2u);
 if((mask&bit)==0u){return false;}
 let landing=vec2i((first+last)/2,row+11);
 return receives(hit+vec2i(0,1),faceOf(landing),at(landing).xyz);
}
fn terminalClaim(slot:u32,bits:u32,base:u32)->u32{
 if(countOneBits(bits)!=1u){return 0u;}
 // A corner sample may land in either covered cell. Require a unique
 // candidate in the cell owning the projected origin.
 var index=slot*24u+3u*firstTrailingBit(bits);
 var goal=0u;
 for(var k=0u;k<2u;k++){
  if(k==1u&&(base+16u)>=view.extent.x){break;}
  let i=index+24u*k;
  let cut=intervals[i];
  let at=cut.w&65535u;
  if(cut.x==0u&&at>base&&at<=base+16u){
   if(goal!=0u){return 0u;}
   goal=at;index=i;
  }
 }
 if(goal==0u){return 0u;}
 let key=intervalKeys[index];
 let x=goal-1u;
 if(x<base||x>=base+16u){return 0u;}
 let last=slot+select(0u,1u,x>base);
 let turn=(intervals[index].w&turnBit)!=0u;
 let stop=x+font[footGlyph*20u]+select(0u,paper+font[turnGlyph*20u],turn);
 if(turn&&stop>base+16u*(last-slot+1u)){
  if(atomicLoad(&command[4u+last+1u])!=0u||any(spans[last+1u].xy!=vec2u(0))){return 0u;}
 }
 for(var s=slot;s<=last;s++){
  let flags=atomicLoad(&command[4u+s]);
  let raw=spans[s].xy;
  if((s!=slot&&flags>>24u!=0u)||!loneLevel(raw)){return 0u;}
  // A distant rim may begin at the far side of the same cell. Its
  // admission is independent, but any width crossing this word wins.
  var seeds=flags&0xffffffu;
  while(seeds!=0u){
   let j=firstTrailingBit(seeds);seeds&=seeds-1u;
   let interval=intervals[s*24u+j];
   let begin=base+16u*(s-slot)+2u*(j/3u);
   if(interval.x!=0u&&begin<stop&&(interval.x&65535u)>x){return 0u;}
  }
  // A level in the same cell can also be the tip of a different object.
  // Only the current horizontal track of this exact shell may yield.
  if(raw.x!=0u){
   if((intervals[index].y&(1u<<(24u+s-slot)))!=0u){return 0u;}
   if(turn&&s==last&&s!=slot){
    if((raw.x&65535u)!=${top}||any((history[contourSlot(s)]&vec4u(65535u))!=vec4u(0))){return 0u;}
   }
   var own=false;
   for(var t=2u;t<=3u;t++){
    if(!presentStroke(s,t)){continue;}
    if(!terminalStroke(s,t,key,intervals[index].y,(intervals[index].w&shortPostBit)!=0u)){return 0u;}
    own=true;
   }
   if(!own){return 0u;}
  }
 }
 return index+1u;
}

// A contact is independent of horizontal history only if every adjacent
// native pen can join it at exactly its proven origin. In that case the
// unchanged row recurrence strictly prefers it to every displaced state.
fn independentGap(delta:i32)->bool{
 for(var i=-${rowRadius};i<=${rowRadius};i++){
  if(delta+i<0||!nativeGap(u32(delta+i))){return false;}
 }
 return true;
}
fn admitTerminal(row:u32,claim:vec4u){
 let x=(claim.w&65535u)-1u;
 let base=row*view.extent.z*24u;
 let start=claim.z;
 let slot=row*view.extent.z+x/16u;
 var end=start;
 // The original admission runs first. Only its own direct level fits
 // can be retired; any curve, crossing or other producer takes priority.
 for(var s=slot;s<=slot+select(0u,1u,x%16u!=0u);s++){
  let raw=spans[s].x;
  if(raw==0u){continue;}
  let j=base+end*2u;
  if(end>=lengthOfRun||regions[j+1u].y!=2u*s+1u||regions[j].x>>16u!=(raw&65535u)){return;}
  end++;
 }
 if(start>0u){
  let prev=regions[base+2u*(start-1u)];
  let edge=layoutCentre(prev.y,prev.x&65535u)+entryEnd(prev.x)-(prev.x&65535u);
  if(!independentGap(i32(x)-i32(edge))){return;}
 }else if(!nativeGap(x)){return;}
 let turn=(claim.w&turnBit)!=0u;
 let count=select(1u,2u,turn);
 let after=x+font[footGlyph*20u]+select(0u,paper+font[turnGlyph*20u],turn);
 if(end<lengthOfRun){
  let next=regions[base+2u*end];
  let tip=layoutCentre(next.y,next.x&65535u);
  if(!independentGap(i32(tip)-i32(after))){return;}
 }
 let writeEnd=start+count;
 if(writeEnd>end){
  let grow=writeEnd-end;
  if(lengthOfRun+grow>=view.extent.z*12u){return;}
  for(var j=lengthOfRun;j>start;j--){
   let k=base+2u*(j-1u);
   regions[k+2u*grow]=regions[k];regions[k+2u*grow+1u]=regions[k+1u];
  }
  lengthOfRun+=grow;
 }else if(writeEnd<end){
  for(var j=end;j<lengthOfRun;j++){
   let k=base+2u*j;
   regions[k-2u]=regions[k];regions[k-1u]=regions[k+1u];
  }
  lengthOfRun--;
 }
 if(turn){
  let origin=x+font[footGlyph*20u]+paper;
  regions[base+2u*start+2u]=vec2u(origin|(turnGlyph<<16u),origin);
  regions[base+2u*start+3u]=vec2u(0u,0x80000000u);
 }
 let spelling=select(footGlyph,32768u|shortPostWord,(claim.w&shortPostBit)!=0u);
 regions[base+2u*start]=vec2u(x|(spelling<<16u),x);
 regions[base+2u*start+1u]=vec2u(0u,0x80000000u);
}
`;
