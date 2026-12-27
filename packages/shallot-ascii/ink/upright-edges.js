// Two upright edges in one cell. The cell spells one or two marks for them.
// Only these facts may choose: which edges cross on this page, where each one
// continues in the rows above and below, and which exact edge printed a mark
// on the last page. Neighbors are read from the copies that sections()
// completed; no cell reads what another one decides in the same pass.
export const uprightEdges = (glyph) => `
struct Crossing{left:vec4i,right:vec4i,choice:u32}
fn edgeInk(slot:u32)->vec2u{return spans[view.extent.z*view.extent.w+slot].zw;}
fn edgeRecord(slot:u32,track:u32)->vec4u{
 let at=view.extent.z*view.extent.w+slot*4u+track*2u;
 return vec4u(regions[at],regions[at+1u]);
}
// The samples of one edge from its own sample to the top or bottom of the cell,
// row by row, only through upright ink that touches.
// z: 0 = no sample, 1 = reaches the seam, 2 = really ends inside, 3 = forks.
fn edgeHalf(ink:vec2u,record:u32,down:bool)->vec3u{
 if((record>>31u)==0u){return vec3u(0);}
 let row=min(7u,((record>>4u)&31u)/2u);
 var band=stroke((ink[row/4u]>>((row%4u)*8u))&255u,(record&15u)/2u);
 if(band==0u){return vec3u(0);}
 var path=vec2u(0);
 for(var k=row;k<8u;k=select(k-1u,k+1u,down)){
  let line=(ink[k/4u]>>((k%4u)*8u))&255u;
  let near=line&(band|(band<<1u)|(band>>1u));
  if(near==0u){return vec3u(path,2u);}
  band=stroke(line,firstTrailingBit(near));
  if((near&~band)!=0u){return vec3u(path,3u);}
  path[k/4u]|=band<<((k%4u)*8u);
 }
 return vec3u(path,1u);
}
// The ink of a cell joins the samples of every surface, and one sample joins
// up to six pixels. Only sections() still sees who drew each pixel, so it
// keeps, for every pixel row, the columns where the surface of the record drew.
fn edgeOwned(track:u32,y:u32)->u32{return (atomicLoad(&ownInk[5u*track+y/4u])>>((y%4u)*8u))&255u;}
// path: the samples of an edge whose own surface crosses the whole cell, or 0.
// facing: its columns in the first (low byte) and last pixel row of the cell,
// each only when its own surface drew every pixel row from the record to there.
// end: columns|row<<8|1<<16 of its last own pixel row, up and down, when the
// edge stops there and no ink at all touches it. 0 = not proven.
struct EdgeProof{path:vec2u,facing:u32,end:vec2u}
fn edgeProof(ink:vec2u,record:u32,track:u32)->EdgeProof{
 var found=EdgeProof(vec2u(0),0u,vec2u(0));
 if((record>>31u)==0u){return found;}
 var own=vec2u(0);var path=vec2u(0);
 for(var y=0u;y<17u;y++){let k=min(7u,y/2u);own[k/4u]|=edgeOwned(track,y)<<((k%4u)*8u);}
 own&=ink;
 for(var way=0u;way<2u;way++){
  let down=way==1u;let half=edgeHalf(own,record,down);
  if(half.z==0u||half.z==3u){continue;}
  let seam=select(0u,16u,down);var last=0u;
  for(var y=min(16u,(record>>4u)&31u);;y=select(y-1u,y+1u,down)){
   let k=min(7u,y/2u);let line=edgeOwned(track,y)&(half[k/4u]>>((k%4u)*8u));
   if(line==0u){break;}
   last=line|(y<<8u)|0x10000u;
   if(y==seam){break;}
  }
  if(last==0u){continue;}
  let y=(last>>8u)&31u;
  if(y==seam){path|=half.xy;found.facing|=(last&255u)<<(8u*way);found.end[way]=last;continue;}
  if(half.z!=2u){continue;}
  let k=min(7u,y/2u);let next=select(k-1u,k+1u,down);let band=(half[k/4u]>>((k%4u)*8u))&255u;
  let past=((half[next/4u]|(ink[next/4u]&~own[next/4u]))>>((next%4u)*8u))&255u;
  if((past&(band|(band<<1u)|(band>>1u)))==0u){found.end[way]=last;}
 }
 if((found.facing&255u)!=0u&&(found.facing>>8u)!=0u){found.path=path;}
 return found;
}
// sections() stores the proofs once behind its other copies: the path, then
// the facing columns with bit 16 = really ends upwards and 17 = downwards.
fn edgePath(slot:u32,track:u32)->vec2u{return regions[6u*view.extent.z*view.extent.w+2u*slot+track];}
fn edgeFacing(slot:u32,track:u32,down:bool)->u32{return (regions[8u*view.extent.z*view.extent.w+slot][track]>>select(0u,8u,down))&255u;}
fn edgeEnds(slot:u32,track:u32,down:bool)->bool{return ((regions[8u*view.extent.z*view.extent.w+slot][track]>>select(16u,17u,down))&1u)!=0u;}
// Twice the middle column of an edge over all eight sample rows. A bent edge
// stands where most of it is, not on the line between its two ends.
fn edgeMiddle(path:vec2u)->i32{
 var sum=4;
 for(var k=0u;k<8u;k++){let line=(path[k/4u]>>((k%4u)*8u))&255u;sum+=i32(firstTrailingBit(line)+firstLeadingBit(line));}
 return sum/8;
}
// Did the exact old stroke of this edge print an upright on the last page,
// within two pixels of that edge, now or as it stood then? 1 no, 2 yes.
// 0 = no old stroke is known, which says nothing about its mark.
// A request that was never printed counts as no.
// y: the old stroke itself.
fn printedUpright(slot:u32,track:u32)->vec2u{
 let link=regions[5u*view.extent.z*view.extent.w+slot][track]&65535u;let record=edgeRecord(slot,track);
 let origin=linkedStroke(slot,track,link,record,edgeInk(slot));
 if(origin==0u){return vec2u(0);}
 let goal=i32((slot%view.extent.z)*16u+(record.w&15u))-1;
 return vec2u(select(1u,2u,emittedUprightDistance(origin,goal,link)<3||strokeWasPrinted(origin)),origin);
}
// Here both are compared where they stood on that page, so no motion and none of its
// rounding takes part. The record names one sample of the edge. From there its
// old ink is followed both ways, one column a row at most, because a mark is
// placed around the middle of a bent edge. A sample is two pixels wide and marks
// aim from its first one, but never before the first pixel of the cell.
fn strokeWasPrinted(origin:u32)->bool{
 let cols=view.extent.z;let size=cols*view.extent.w;let cell=(origin-1u)/4u;let row=cell/cols;
 let record=history[strokeSlot(cell,(origin-1u)%4u,true)].w;
 let ink=history[(5u-u32(view.history.y))*size+cell].xy;
 let first=(record&15u)/2u;let start=i32((record>>4u)&15u)/2;
 var sum=2*i32(first);var count=1;
 for(var way=-1;way<2;way+=2){
  var at=first;
  for(var y=start+way;y>=0&&y<8;y+=way){
   let line=(ink[u32(y)/4u]>>((u32(y)%4u)*8u))&255u;
   if(((line>>at)&1u)==0u){
    if(at>0u&&((line>>(at-1u))&1u)!=0u){at--;}
    else if(at<7u&&((line>>(at+1u))&1u)!=0u){at++;}
    else{break;}
   }
   sum+=2*i32(at);count++;
  }
 }
 let goal=i32((cell%cols)*16u)+max(0,(sum+count/2)/count-1);
 let old=(7u-u32(view.history.y))*size+row*cols;let tags=(21u-u32(view.history.y))*size+row*cols;
 let high=min(i32(view.extent.x)-1,goal+2);
 for(var b=u32(max(0,goal-2));i32(b)<=high;b=(b/4u+1u)*4u){
  let prior=history[old+b/16u][(b%16u)/4u];
  if(prior>>16u==${glyph}u&&abs(i32(prior&65535u)-goal)<3&&history[tags+b/16u][(b%16u)/4u]==origin){return true;}
 }
 return false;
}
// choice: 0 = not two separate edges that both cross, 1 = only the left one
// printed, 2 = only the right one, 3 = both, 4 = the last page does not tell.
fn printedChoice(slot:u32)->u32{
 let one=printedUpright(slot,0u);let two=printedUpright(slot,1u);let printed=vec2u(one.x,two.x);
 // After a camera move both edges can match one old stroke. Its single mark
 // is not a mark for each of them.
 if(one.y==two.y){return 4u;}
 if(all(printed==vec2u(2))){return 3u;}
 if(all(printed!=vec2u(0))&&printed.x!=printed.y){return select(1u,2u,printed.y==2u);}
 return 4u;
}
fn edgeWide(m:vec2u)->vec2u{return m|((m&vec2u(0x7f7f7f7fu))<<vec2u(1))|((m&vec2u(0xfefefefeu))>>vec2u(1));}
fn crossingEdges(slot:u32,top:u32,bottom:u32)->Crossing{
 var found=Crossing(vec4i(0),vec4i(0),0u);
 let a=edgePath(slot,0u);if(all(a==vec2u(0))){return found;}
 let b=edgePath(slot,1u);if(all(b==vec2u(0))||any((a&b)!=vec2u(0))){return found;}
 // Each run follows its own samples only, between its own part of the ports.
 // z = 0: the neighboring cell does not continue this edge, so it has no run.
 // Its own samples, one column of tolerance, must carry the straight run too:
 // a bowl whose ends stand above each other is not an upright.
 found.left=follow(edgeWide(a),a,top&a.x,bottom&(a.y>>24u),true);
 found.right=follow(edgeWide(b),b,top&b.x,bottom&(b.y>>24u),true);
 found.choice=printedChoice(slot);
 return found;
}
// Where this edge goes on in the next row: slot*2+track+1. Same owner, path and
// depth, proven up to the seam on both sides, and touching across it, also over
// a cell boundary. 0 = it really ends here. 0xffffffff = nothing proves whether
// or where it goes on: foreign ink, a surface in front, or no proof at all.
const edgeUnknown=0xffffffffu;
fn edgeBeyond(slot:u32,track:u32,up:bool)->u32{
 let cols=view.extent.z;let row=slot/cols;
 if(select(row+1u>=view.extent.w,row==0u,up)){return edgeUnknown;}
 let key=edgeRecord(slot,track);let next=select(slot+cols,slot-cols,up);
 let leave=edgeFacing(slot,track,!up)<<8u;
 let reach=leave|(leave<<1u)|(leave>>1u);
 var ink=0u;
 for(var d=0u;d<3u;d++){
  let side=(4u-d)%3u;  // own column, left, right
  if((side==0u&&slot%cols==0u)||(side==2u&&slot%cols+1u==cols)){continue;}
  let other=next+side-1u;let mask=edgeInk(other);
  let seam=reach&(select(mask.x&255u,mask.y>>24u,up)<<(8u*side));
  if(seam==0u){continue;}
  ink|=seam;
  for(var t=0u;t<2u;t++){
   let record=edgeRecord(other,t);
   if((record.w>>31u)==0u||any(record.xy!=key.xy)||((record.w^key.w)&0x01fffe00u)!=0u){continue;}
   let za=bitcast<f32>(key.z);let zb=bitcast<f32>(record.z);
   if(abs(za-zb)>depthTolerance(max(abs(za),abs(zb)),0.025)){continue;}
   if((reach&(edgeFacing(other,t,up)<<(8u*side)))!=0u){return other*2u+t+1u;}
  }
 }
 return select(edgeUnknown,0u,ink==0u&&edgeEnds(slot,track,!up));
}
// One mark for two edges, decided once for every row in which both cross side
// by side. The proven prints of all these rows on the last page count together
// and come first. If they tie, the edge that goes on alone past these rows is
// drawn, as it is drawn there. 0 = undecided, 1 = left, 2 = right.
fn sharedEdge(slot:u32)->u32{
 var alone=vec2i(0);var printed=vec2i(0);
 let own=printedChoice(slot);if(own<3u){printed[own-1u]++;}
 for(var way=0u;way<2u;way++){
  let up=way==0u;var at=slot;
  for(var r=0u;r<view.extent.w;r++){
   let a=edgeBeyond(at,0u,up);let b=edgeBeyond(at,1u,up);
   // One edge wins only when the other one really ends. An end that is not
   // proven says nothing about either.
   if(a==edgeUnknown||b==edgeUnknown||(a==0u&&b==0u)){break;}
   if(a==0u||b==0u){alone[select(0u,1u,a==0u)]++;break;}
   let next=(a-1u)/2u;
   if((b-1u)/2u!=next||((a-1u)&1u)!=0u||((b-1u)&1u)!=1u){break;}
   let one=edgePath(next,0u);let two=edgePath(next,1u);
   let crosses=vec2<bool>(any(one!=vec2u(0)),any(two!=vec2u(0)));
   if(crosses.x!=crosses.y){
    let stops=select(0u,1u,crosses.x);
    if(edgeEnds(next,stops,!up)){alone[1u-stops]++;}
    break;
   }
   if(!crosses.x||any((one&two)!=vec2u(0))){break;}
   let last=printedChoice(next);if(last<3u){printed[last-1u]++;}
   at=next;
  }
 }
 if(printed.x!=printed.y){return select(1u,2u,printed.y>printed.x);}
 if(alone.x!=alone.y){return select(1u,2u,alone.y>alone.x);}
 return 0u;
}
`;
