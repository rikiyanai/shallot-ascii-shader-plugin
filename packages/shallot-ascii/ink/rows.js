// One row of marks with the blanks that the font has: every mark near its line,
// none over another.
import { contactAdmission } from './compact-contacts.js';
import { contourWords } from './contour-words.js';
import { id, indices, rowTransitionOffset } from './font.js';
import { rowLayout, uprightAxes } from './native-row-layout.js';
import { toneLayout } from './native-tone-layout.js';
import { terminalAdmission } from './terminal-contact.js';
export const rows = `${contourWords}
fn nativeGap(n:u32)->bool{
 // 11 = 1 modulo 5, so the smallest possible count of wide spaces is n % 5.
 return n>=11u*(n%5u);
}
${rowLayout(rowTransitionOffset)}
${toneLayout}
// Each row owns the measured chord scratch once curves has consumed it.
// Store one ordered record per stroke or whole word. The admission cursor gives
// a feasible path, but does not commit any spaces or mark positions.
var<private> lengthOfRun:u32;
// Current tracks left after a curve claim, retained with each admitted mark.
var<private> admissionTracks:u32;
// Which of five places around a goal follow this end with a legal native gap.
// Bit n of the two words says that a gap of n pixels is legal. From 40 on all are.
fn placesAfter(end:i32,goal:u32,places:u32)->u32{
 let n=i32(goal)-2-end;
 if(n<-4){return 0u;}
 if(n>=40){return places;}
 if(n<0){return places&(0xce718c21u<<u32(-n));}
 if(n>=32){return places&(0xffffff7bu>>u32(n-32));}
 return places&((0xce718c21u>>u32(n))|select(0u,0xffffff7bu<<((32u-u32(n))&31u),n>0));
}
// The cursor only ever moves right, so marks pushed by a pixel or two could
// push the last one out of the viewport although the row has room for all.
// Find native spaces that keep every moved mark within two pixels of its edge.
// The walk ends at the first mark that may stay. Returns the new cursor, or 0
// when the row has no such spelling; nothing has moved then.
fn makeRoom(row:u32,width:u32,start:u32)->u32{
 let base=row*view.extent.z*24u;var places=0u;var goal=start;
 for(var d=0u;d<5u;d++){let x=i32(start+d)-2;if(x>=0&&x+i32(width)<=i32(view.extent.x)){places|=1u<<d;}}
 let last=places;var first=lengthOfRun;var end=0;var fits=false;
 while(places!=0u){
  if(first==0u){fits=placesAfter(0,goal,places)!=0u;break;}
  let index=base+2u*first-2u;let info=regions[index];
  let after=i32(entryEnd(info.x));let size=after-i32(info.x&65535u);
  if(placesAfter(after,goal,places)!=0u){end=after;fits=true;break;}
  // Two spellings of one rim, or a crossing word, keep their exact place.
  if((regions[index+1u].y>>30u)==3u||((info.x>>31u)!=0u&&isCrossingWord((info.x>>16u)&0x7fffu))){break;}
  var before=0u;
  for(var d=0u;d<5u;d++){let x=i32(info.y+d)-2;if(x>=0&&placesAfter(x+size,goal,places)!=0u){before|=1u<<d;}}
  // The places wait above the goal until the way forward picks one.
  regions[index].y=info.y|(before<<16u);places=before;goal=info.y;first--;
 }
 for(var k=first;k<lengthOfRun;k++){
  let index=base+2u*k;let info=regions[index];let edge=info.y&65535u;
  regions[index].y=edge;
  if(fits){
   let x=nearestPlace(edge,placesAfter(end,edge,info.y>>16u));
   end=x+i32(entryEnd(info.x)-(info.x&65535u));regions[index].x=(info.x&0xffff0000u)|u32(x);
  }
 }
 if(!fits){return 0u;}
 return u32(nearestPlace(start,placesAfter(end,start,last)))+width;
}
// The middle place first, then one pixel left, one right, two left, two right.
fn nearestPlace(goal:u32,places:u32)->i32{
 if((places&14u)!=0u){return i32(goal)+select(select(1,-1,(places&2u)!=0u),0,(places&4u)!=0u);}
 return i32(goal)+select(select(0,2,(places&16u)!=0u),-2,(places&1u)!=0u);
}
// Marks that pass the end of the row wait here, in order: glyph and shift,
// start, tracks, and the number of a member within its curve word.
var<private> late:array<vec4u,6>;
var<private> lateCount:u32;
fn afterPen(pen:u32,targetX:u32)->u32{
 if(pen>=targetX){return pen;}
 let gap=targetX-pen;return pen+(gap/11u)*11u+((gap%11u+2u)/5u)*5u;
}
fn place(pen:u32,row:u32,entry:u32,start:u32)->u32{return placeMember(pen,row,entry,start,0u);}
fn placeMember(pen:u32,row:u32,entry:u32,start:u32,member:u32)->u32{
 if(entry==0u){return pen;}
 let g=entry&65535u;let targetX=u32(max(0,i32(start)+(bitcast<i32>(entry)>>16u)));
 let x=afterPen(pen,targetX);
 if(lateCount!=0u||x+font[g*20u]>view.extent.x){
  if(lateCount<6u){late[lateCount]=vec4u(entry,start,admissionTracks,member);lateCount++;}
  return pen;
 }
 return putStroke(row,g,x,targetX,start);
}
// The one place that searches for room, so it is compiled only once.
fn placeLate(row:u32,start:u32)->u32{
 var pen=start;var cut=false;let tracks=admissionTracks;
 for(var n=0u;n<lateCount;n++){
  let mark=late[n];
  // Without room for one member the rest of that word goes, not the next word.
  cut=cut&&mark.w>1u;if(cut){continue;}
  let g=mark.x&65535u;let targetX=u32(max(0,i32(mark.y)+(bitcast<i32>(mark.x)>>16u)));
  var x=afterPen(pen,targetX);
  if(x+font[g*20u]>view.extent.x){
   let room=makeRoom(row,font[g*20u],targetX);
   if(room==0u){cut=mark.w!=0u;continue;}
   x=room-font[g*20u];
  }
  admissionTracks=mark.z;pen=putStroke(row,g,x,targetX,mark.y);
  // A visible word prefix remains a curve member, not a raw cell glyph.
  if(mark.w!=0u){regions[row*view.extent.z*24u+2u*(lengthOfRun-1u)+1u].y=0x80000000u;}
 }
 lateCount=0u;admissionTracks=tracks;
 return pen;
}
fn putStroke(row:u32,g:u32,x:u32,targetX:u32,start:u32)->u32{
 let index=row*view.extent.z*24u+2u*lengthOfRun;
 regions[index]=vec2u(x|(g<<16u),targetX);
 regions[index+1u]=vec2u(admissionTracks,2u*(row*view.extent.z+min(view.extent.z-1u,start/16u))+((start/8u)&1u)+1u);
 lengthOfRun++;
 return x+font[g*20u];
}
// Fit a complete native line, including the legal 5/11-pixel gap between
// each pair. Nine positions let a join borrow clearance from the preceding
// slant instead of propagating its greedy displacement through a level run.
// Every window includes the original feasible path; no admitted mark is lost.
// Two scratch records hold each mark and its nine four-bit predecessors.
// Use immutable contour demands, never the in-flight solve of another row.
fn markStroke(slot:u32,glyph:u32,x:u32,component:u32,tracks:u32,allowed:u32)->vec2u{
 let edge=contourSlot(slot);
 var first=0u;
 for(var j=0u;j<tracks;j++){
  let t=j^((x>>3u)&1u);
  if((allowed&(1u<<t))==0u||(history[edge][t]&0x1ffffu)!=(glyph|(component<<16u))||!presentStroke(slot,t)){continue;}
  let tag=slot*4u+t+1u;
  if(first==0u){first=tag;}
  let origin=sourceStroke(slot,t,history[linkCell(slot,false)][t]);
  if(origin!=0u){return vec2u(tag,origin);}
 }
 return vec2u(first,0u);
}
${uprightAxes(indices.get('|'))}
// Only rows containing a cooperative interval take this branch. Unrelated
// demands retain their exact positions and provenance from the same solve.
// Two demand records supply four output slots even when a rim was open.
fn chooseRimPaths(row:u32){
 let cols=view.extent.z;let base=row*cols*24u;
 var n=0u;var pen=0u;
 for(var i=0u;i<lengthOfRun;){
  let index=base+2u*i;
  let info=regions[index];let path=regions[index+1u];
  if((path.y>>31u)!=0u){
   let proof=path.x>>4u;
   let count=proof&3u;
   let lo=proof>>12u;let hi=path.y&65535u;
   var next=view.extent.x;
   if(i+count<lengthOfRun){next=regions[index+2u*count].x&65535u;}
   let crown=isCrownTurn(info.x);
   let chosen=placePair(base+n,pen,next,lo,hi,(proof>>2u)&1023u,crown);
   if(chosen!=0u){
    // Only update evidence originally supplied by this very flank.
    let dst=contourSlot(row*cols+((path.y>>16u)&8191u));
    for(var t=2u;t<4u;t++){
     if((path.y&(1u<<(27u+t)))!=0u){
      history[dst][t]=(history[dst][t]&0x1ffffffu)|(chosen<<25u);
     }
    }
    n+=select(4u,3u,crown);i+=count;pen=entryEnd(regions[base+n-1u].x);continue;
   }
  }
  regions[base+n]=vec2u(info.x,select(path.y,0u,(path.y>>31u)!=0u));
  pen=entryEnd(info.x);n++;i++;
 }
 // Expand the selected literal records before history and emission.
 for(var i=n;i>0u;i--){
  let v=regions[base+i-1u];
  regions[base+2u*(i-1u)]=vec2u(v.x,v.x&65535u);
  regions[base+2u*(i-1u)+1u]=vec2u(0u,v.y);
 }
 lengthOfRun=n;
}
fn solveLine(row:u32){
 var alternatives=0u;
 let cols=view.extent.z;
 let base=row*cols*24u;
 let size=cols*view.extent.w;
 let current=(6u+u32(view.history.y))*size+row*cols;
 let previous=(7u-u32(view.history.y))*size;
 let inf=0x0fffffffu;
 var cost=RowCosts(vec4u(inf),vec4u(4u,inf,inf,inf),inf);
 var end=0u;
 var winner=4u;
 for(var j=0u;j<lengthOfRun;j++){
  let index=base+2u*j;
  let info=regions[index];
  let glyph=info.x>>16u;
  var width=0u;
  if((glyph&0x8000u)!=0u){width=wordWidth(glyph&0x7fffu);}
  else{width=font[glyph*20u];}
  // Center the lattice on absolute geometric demand. Keep the initial
  // legal native spelling reachable even if adjacent windows overlap.
  let fallback=info.x&65535u;
  let x=layoutCentre(info.y,fallback);
  let gap=i32(x)-i32(end);
  let goal=i32(info.y);
  var anchor=goal;
  let round=(glyph&0x8000u)!=0u;
  var bestDistance=3;
  let seed=regions[index+1u].y;
  let curveMember=round||(seed>>31u)!=0u;
  let tile=select(row*cols+min(cols-1u,info.y/16u),(seed-1u)/2u,seed!=0u&&!curveMember);
  let component=select(0u,(seed-1u)&1u,seed!=0u&&!curveMember);
  var correspondence=vec2u(0);var link=0u;var along=false;var localOnly=false;var drawnBy=0u;
  if(!curveMember){
   if(glyph==${id('|')}){let placed=placedUprightCorrespondence(2u*tile+component+1u);correspondence=select(placed.xy,vec2u(0),placed.z==2u);localOnly=placed.z==1u;drawnBy=placed.x;}
   else{
    // Admission may leave one visible lane of an overlapping mark. A
    // covered lane cannot lend its history or become the new owner tag.
    let admitted=regions[index+1u].x;
    correspondence=markStroke(tile,glyph,x,component,4u,select(15u,admitted,admitted!=0u));
   }
   if(correspondence.x!=0u){let t=(correspondence.x-1u)%4u;link=history[linkCell(tile,false)][t];along=t>=2u||width==16u;}
  }
  // Reuse only the exact emitted fragment authorized by the current match.
  // The second window can recover legal same-row spacing, never a stranger
  // with the same glyph. Both windows retain the two-pixel baseline.
  var known=false;
  var axial=false;
  // A clipped curve prefix has no upright span or stroke provenance of its own.
  if(glyph==${id('|')}&&!curveMember){
   let joint=sharedUpright(row,goal,2u*tile+component+1u,correspondence,localOnly);
   axial=joint.y!=0;
   if(axial){anchor=joint.x;known=true;}
  }
  // A joint has already considered its own validated origin together with
  // the matching neighbors. Do not scan that origin again independently.
  if(!axial&&correspondence.y!=0u){
   let oldRow=((correspondence.y-1u)/4u)/cols;
   let old=previous+oldRow*cols;
   let tags=(21u-u32(view.history.y))*size+oldRow*cols;
   // Level and full-width marks belong to the row columns. Surface motion
   // along that row does not move their native text anchors.
   let dx=select(i32(link&63u)-16,0,along);
   for(var way=0u;way<select(1u,2u,dx!=0);way++){
   let centreX=goal-select(dx,0,way==1u);
   let limit=min(i32(view.extent.x)-1,centreX+2);
   for(var b=u32(max(0,centreX-2));i32(b)<=limit;){
    let prior=history[old+b/16u][(b%16u)/4u];
    // Hold uprights while the edge remains underneath the old position;
    // otherwise the moved anchor is usually outside the native gap lattice.
    let held=i32(prior&65535u);
    let pos=select(held+dx,held,abs(held-goal)<3);
    if(history[tags+b/16u][(b%16u)/4u]==correspondence.y&&prior!=0u&&prior>>16u==glyph&&abs(pos-goal)<bestDistance){anchor=pos;bestDistance=abs(pos-goal);known=true;}
    b=(b/4u+1u)*4u;
   }
   }
  }
  // New marks yield within the same legal row solve; remembered strokes
  // resist churn without freezing unsupported glyphs or the camera.
  let step=rowAdvance(gap,i32(x),anchor,goal,width,view.extent.x,axial,known||curveMember,cost);
  cost=step.cost;winner=step.winner;
  end=x+width;
  regions[index]=vec2u((glyph<<16u)|x,step.path.x);
  // A released mark with two owners still records which live stroke drew it.
  // The next page can then prove that exact mark. Nothing is held here.
  if((seed>>30u)==3u){
   // State eight uses four bits, leaving the chord's evidence intact.
   let hints=regions[index+1u].x;
   regions[index+1u]=vec2u(step.path.y|(seed<<4u),0x80000000u|hints);
   alternatives+=4u-(seed&3u);
  }else{regions[index+1u]=vec2u(step.path.y,select(correspondence.x,drawnBy,drawnBy!=0u));}
 }
 // Backtracking is right-to-left. Keep the rightmost mark in each
 // four-pixel history slot, as in forward native reading order.
 var occupiedBin=0xffffffffu;
 for(var j=lengthOfRun;j>0u;j--){
  let index=base+2u*(j-1u);
  let info=regions[index];
  let settled=info.x+winner-4u;
  regions[index].x=settled;
  let pos=settled&65535u;
  if(alternatives==0u&&pos/4u!=occupiedBin){
   history[current+pos/16u][(pos%16u)/4u]=settled;
   history[(20u+u32(view.history.y))*size+row*cols+pos/16u][(pos%16u)/4u]=regions[index+1u].y;
   occupiedBin=pos/4u;
  }
  let path=select(info.y,regions[index+1u].x,winner==8u);
  winner=(path>>(4u*(winner%8u)))&15u;
 }
 if(alternatives!=0u){
  // Passage scratch owns the final two slots of each source column.
  if(lengthOfRun+alternatives<=cols*11u){chooseRimPaths(row);}
  for(var j=lengthOfRun;j>0u;j--){
   let index=base+2u*(j-1u);let settled=regions[index].x;let pos=settled&65535u;
   if(pos/4u==occupiedBin){continue;}
   history[current+pos/16u][(pos%16u)/4u]=settled;
   let tag=regions[index+1u].y;
   history[(20u+u32(view.history.y))*size+row*cols+pos/16u][(pos%16u)/4u]=select(tag,0u,(tag>>31u)!=0u);
   occupiedBin=pos/4u;
  }
 }
}
fn spell(pen:u32,row:u32,entry:u32)->u32{
 if(entry==0u){return pen;}
 let id=entry&65535u;
 let width=wordWidth(id);
 if(width==0u){return pen;}
 let targetX=entry>>16u;
 var x=pen;
 if(isCrossingWord(id)||(id==crownWord&&nativeGap(targetX-pen))){x=targetX;}
 else if(x<targetX){let gap=targetX-x;x+=(gap/11u)*11u+((gap%11u+2u)/5u)*5u;}
 if(lateCount!=0u||x+width>view.extent.x){
  // Keep a visible prefix at the viewport boundary, behind marks that wait.
  let offset=wordStart(id);
  var cursor=pen;
  for(var n=0u;n<font[offset+1u];n++){
   let next=placeMember(cursor,row,font[offset+2u+n],targetX,n+1u);
   if(next==cursor){continue;}
   // A visible word prefix remains a curve member, not a raw cell glyph.
   regions[row*view.extent.z*24u+2u*(lengthOfRun-1u)+1u].y=0x80000000u;
   cursor=next;
  }
  return cursor;
 }
 regions[row*view.extent.z*24u+2u*lengthOfRun]=vec2u(x|((id|0x8000u)<<16u),targetX);
 regions[row*view.extent.z*24u+2u*lengthOfRun+1u]=vec2u(0);
 lengthOfRun++;
 return x+width;
}
// Require the same tangent on the other side of each row boundary.
// A curved flank can cross this row just like a diagonal but turns away
// at one of the two ends. Read only the immutable directional masks.
fn continuation(row:u32,x:u32,length:u32,upper:bool,left:bool,source:vec4u)->bool{
 if((upper&&row==0u)||(!upper&&row+1u>=view.extent.w)){return false;}
 let other=select(row+1u,row-1u,upper);
 let size=view.extent.z*view.extent.w;
 var hits=0u;
 for(var j=1u;j<=4u;j++){
  let dx=j*2u;
  let pos=select(x+dx-1u,x-dx,left);
  if(pos>=view.extent.x){return false;}
  let cell=other*view.extent.z+pos/16u;
  let t=select(2u,3u,upper);
  let record=history[strokeSlot(cell,t,false)];
  if(record.w==0u||any(source.xy!=record.xy)||((source.w^record.w)&0x01fffe00u)!=0u){continue;}
  let edge=history[(4u+u32(view.history.y))*size+cell].zw;
  let reach=min(7u,(dx*8u)/length);
  let y=select(reach,7u-reach,upper);
  let bit=1u<<y;
  let ys=rowsOf(edge&(vec2u(0x01010101u)<<vec2u((pos/2u)%8u)));
  hits+=u32((ys&(bit|(bit>>1u)|(bit<<1u)))!=0u);
 }
 return hits>=3u;
}
// A shallow diagonal can occupy more than one column in a single row.
// Fit the full horizontal mask before choosing the native width. Refuse
// branches, openings, unrelated surfaces and already claimed curves.
fn crossing(slot:u32,col:u32,pen:u32)->vec3u{
 let cols=view.extent.z;
 let masks=(4u+u32(view.history.y))*cols*view.extent.w;
 var x0=0u;var start=0u;var last=0u;var previous=0u;
 var src=vec4u(0);var ends=vec4u(0);
 for(var j=0u;j<4u&&col+j<cols;j++){
  let index=slot+j;
  let edge=history[masks+index];
  let h=edge.zw;
  let occupied=columns(h);
  if(occupied==0u||(atomicLoad(&command[4u+index])&0xffffffu)!=0u){break;}
  let a=firstTrailingBit(occupied);let b=firstLeadingBit(occupied);
  if(countOneBits(occupied)!=b-a+1u||bits(h|edge.xy)>i32(2u*(b-a+1u)+2u)){break;}
  let left=rowsOf(h&(vec2u(0x01010101u)<<vec2u(a)));
  let right=rowsOf(h&(vec2u(0x01010101u)<<vec2u(b)));
  if(countOneBits(left)>2u||countOneBits(right)>2u){break;}
  let y=u32(centre(left));let z=u32(centre(right));
  if(j==0u){
   if((left&129u)==0u){break;}
   start=left&128u;last=select(0u,7u,start!=0u);
   x0=col*16u+a*2u;
  }else if(a!=0u||abs(i32(y)-i32(last))>1){break;}
  let rising=start!=0u;
  if(select((z<y),(z>y),rising)){break;}
  let part=spans[index].xy;
  let g=part.x&65535u;
  // A rising edge that begins in the right half already left a small mark
  // there. The word replaces it.
  let lead=j==0u&&g==0u&&(part.y&65535u)==${id('_')};
  if((part.y!=0u&&!lead)||!(g==0u||g==${id('─')}||g==${id('￣')}||g==${id('＿')}||
     g==${id('／')}||g==${id('＼')}||g==${id('-')}||g==${id('_')})){break;}
  for(var k=0u;k<2u;k++){
   if(h[k]==0u){continue;}
   let record=history[strokeSlot(index,2u+k,false)];
   if(record.w==0u){return vec3u(0);}
   if(src.w==0u){src=record;}
   if(any(record.xy!=src.xy)||((src.w^record.w)&0x01fffe00u)!=0u){return vec3u(0);}
   let depth=bitcast<f32>(record.z);let z0=bitcast<f32>(src.z);
   if(abs(z0-depth)>0.025*max(abs(z0),abs(depth))){return vec3u(0);}
   let tag=sourceStroke(index,2u+k,history[linkCell(index,false)][2u+k]);
   if(tag!=0u){
    let old=(3u-u32(view.history.y))*cols*view.extent.w+(tag-1u)/4u;
    let held=(history[old][(tag-1u)%4u]>>25u)&63u;
    if(isCrossingWord(held)){previous=held;}
   }
  }
  last=z;ends[j]=select(z,7u-z,rising);
  if((right&select(128u,1u,rising))!=0u){
   var x1=(col+j)*16u+(b+1u)*2u;
   // The first cell already includes the edge's first few pixels. Include
   // its last few too when they fall just past this cell's border.
   if(b==7u&&col+j+1u<cols){
    let after=history[masks+index+1u].zw;
    let level=select(after.y>>24u,after.x,rising);
    let along=firstTrailingBit(~(level&255u));
    if(along<=3u&&x1+2u*along<=x0+54u){x1+=2u*along;}
   }
   let length=x1-x0;
   // Both ends now count, so an edge measures longer than its own cell. A steep
   // one needs no word: ask for more to start one than to keep it.
   if(length<select(24u,22u,previous!=0u)||length>54u){break;}
   // Reject a level run with a bend at the end. Every intermediate
   // seam must be within one bin of the same chord.
   for(var k=0u;k<j;k++){
    let dx=(col+k+1u)*16u-x0-1u;
    if(abs(i32((2u*ends[k]+1u)*length)-i32(dx*16u))>i32(2u*length)){return vec3u(0);}
   }
   if(!continuation(slot/cols,x0,length,!rising,true,src)||
      !continuation(slot/cols,x1,length,rising,false,src)){break;}
   var word=crossingWord(length,rising,previous);
   let smallest=crossingBase+select(0u,3u,rising);
   let limit=min(view.extent.x,max(x1,(col+j+1u)*16u));
   // A legally spellable gap needs no quantization. Near a boundary
   // try both adjacent offsets, then the next narrower pair of ends.
   loop{
    let width=wordWidth(word);
    let goal=(x0+x1-width)/2u;
    for(var d=0u;d<5u;d++){
     let atX=goal+select(d/2u,0u-(d+1u)/2u,(d&1u)!=0u);
     if(atX>=pen&&atX<limit&&atX+width<=limit&&nativeGap(atX-pen)){
      return vec3u(word,atX,j);
     }
    }
    if(word==smallest){break;}
    word--;
   }
   break;
  }
  if(b!=7u){break;}
 }
 return vec3u(0);
}
// Open rim slices outside their word band hide only their own surface. A mark is
// hidden when every current track bound to it belongs to a blanked surface.
// Without a bound track, all visible tracks in the cell must agree.
// Bits: 1 = left mark, 2 = right mark, 4 = a blanked horizontal rim.
fn blankMarks(slot:u32,entries:vec2u,a:vec2u,b:vec2u,near:vec2u)->u32{
 let mask=history[(4u+u32(view.history.y))*view.extent.z*view.extent.w+slot];
 if(all(entries==vec2u(0))&&all(mask.zw==vec2u(0))){return 0u;}
 let first=strokeSlot(slot,0u,false);
 let r0=history[first];let r1=history[first+1u];
 let r2=history[first+2u];let r3=history[first+3u];
 let ink=vec4u((mask.x|mask.y)&0x0f0f0f0fu,(mask.x|mask.y)&0xf0f0f0f0u,mask.z,mask.w);
 let valid=vec4u(r0.w,r1.w,r2.w,r3.w)>>vec4u(31u);
 let seen=(ink!=vec4u(0))&(valid!=vec4u(0));
 let kx=vec4u(r0.x,r1.x,r2.x,r3.x);let ky=vec4u(r0.y,r1.y,r2.y,r3.y);
 let covers=((kx==vec4u(a.x))&(ky==vec4u(a.y)))|
  ((kx==vec4u(b.x))&(ky==vec4u(b.y)))|
  ((kx==vec4u(near.x))&(ky==vec4u(near.y)));
 let hit=seen&covers;
 if(!any(hit)){return 0u;}
 let other=seen&(!covers);
 let alone=!any(other);
 let votes=history[contourSlot(slot)]&vec4u(0x1ffffu);
 let left=votes==vec4u(entries.x&65535u);
 let right=votes==vec4u((entries.y&65535u)|65536u);
 let hideLeft=entries.x!=0u&&!any(other&left)&&(alone||any(hit&left));
 let hideRight=entries.y!=0u&&!any(other&right)&&(alone||any(hit&right));
 let survivors=u32(other.x)|(u32(other.y)<<1u)|(u32(other.z)<<2u)|(u32(other.w)<<3u);
 return 128u|(survivors<<8u)|select(0u,1u,hideLeft)|select(0u,2u,hideRight)|select(0u,4u,hit.z||hit.w);
}
${contactAdmission}
${terminalAdmission(id('─'), id('￣'), id('＿'))}
fn planRow(row:u32){
 var pen=0u;var covered=0u;var terminal=0u;
 // Surface key and visible end of the two farthest-reaching blank bands.
 var bandA=vec3u(0);var bandB=vec3u(0);
 for(var col=0u;col<view.extent.z;col++){
  let cell=row*view.extent.z+col;
  history[curveCell(cell,false)]=vec4u(0);
  // Curves have consumed the prior word. Only emitted words may renew it.
  // Only horizontal tracks carry curve words. The vertical tracks must
  // stay immutable while neighboring workgroups read them for joints.
  let edge=contourSlot(cell);
  history[edge].z&=0x1ffffu;
  history[edge].w&=0x1ffffu;
 }
 var prevKey=vec2u(0);var prevEnd=0u;
 // A shared word consumes two complete current spans. Intervening demand
 // cannot release either child; this claim ends at the pair's own end.
 var jointKeys=vec4u(0);var jointEnd=0u;
 var pendingSide=0u;var pendingEnd=0u;
 // Right side of the last word, until another stroke is placed after it.
 var clearFrom=0u;
 for(var c=0u;c<=view.extent.z;c++){
  if(lateCount!=0u){pen=placeLate(row,pen);}
  if(c==view.extent.z){break;}
  let slot=row*view.extent.z+c;
  var part=spans[slot];let base=c*16u;admissionTracks=15u;
  if(pendingEnd!=0u&&base+13u>(pendingSide>>16u)){
   let entry=pendingSide;let limit=pendingEnd;pendingEnd=0u;
   covered=max(covered,limit-3u);
   let width=wordWidth(entry&65535u);
   if(pen+width<=limit){pen=spell(pen,row,(entry&65535u)|(min(limit-width,entry>>16u)<<16u));clearFrom=limit-4u;}
  }
  var found=false;
  // The parallel curve pass records occupied slots in native scan order.
  let mask=atomicLoad(&command[4u+slot]);
  let seeds=mask&0xffffffu;
  var occupied=seeds;
  while(occupied!=0u){
   let j=firstTrailingBit(occupied);occupied&=occupied-1u;
   let address=slot*24u+j;let words=intervals[address];
   if(words.x==0u){continue;}
   let start=base+(j/3u)*2u;let key=intervalKeys[address];
   if(start<jointEnd&&(all(jointKeys.xy==key)||all(jointKeys.zw==key))){continue;}
   if(start<prevEnd&&all(prevKey==key)){continue;}
   var best=words;var mate=0u;var ambiguous=false;
   let end=min(view.extent.z*24u,(words.x&65535u)*3u/2u);
   for(var tile=c;tile*24u<end;tile++){
    var candidates=select(atomicLoad(&command[4u+row*view.extent.z+tile])&0xffffffu,occupied,tile==c);
    while(candidates!=0u){
     let k=tile*24u+firstTrailingBit(candidates);candidates&=candidates-1u;
     if(k>=end){break;}
     let next=row*view.extent.z*24u+k;
     let q=intervals[next];
     if(all(intervalKeys[next]==key)){if(q.x>best.x){best=q;}continue;}
     if(q.x!=0u&&singleFlanks(words)){
      if(mate==0u){mate=next+1u;}
      else if(any(intervalKeys[mate-1u]!=intervalKeys[next])){ambiguous=true;}
      else if(q.x>intervals[mate-1u].x){mate=next+1u;}
     }
    }
   }
   // A curve owns its cap band for stroke selection only. Tone is fitted
   // independently between the actual emitted glyphs in place().
   prevEnd=best.x&65535u;prevKey=key;
   if(best.y==0u&&best.z!=0u){
    if(all(bandA.xy==key)){bandA.z=max(bandA.z,prevEnd);}
    else if(all(bandB.xy==key)){bandB.z=max(bandB.z,prevEnd);}
    else if(bandA.z<=bandB.z){bandA=vec3u(key,prevEnd);}
    else{bandB=vec3u(key,prevEnd);}
    continue;
   }
   found=true;
   covered=max(covered,prevEnd);
   if(best.y==0u){continue;}
   // Six low bits name a word. Recover the shared envelope selected
   // by this row before handing the glyph entries to native layout.
   let original=best;
   if((best.y&candidateCrown)!=0u){best.z=0u;}
   let band=(best.x>>16u)&7u;
   let rank=(best.y>>6u)&31u;
   let breadth=(best.w>>6u)&511u;
   best.y&=0xffff003fu;best.w&=0xffff003fu;
   let limit=min(view.extent.x,prevEnd+3u);
   if(pen>=limit){continue;}

   let leftWidth=wordWidth(best.y&65535u);
   let rightWidth=wordWidth(best.w&65535u);
   let leftX=best.y>>16u;
   let beforeStroke=pen;
   pen=place(pen,row,dashBetween(pen,row,clearFrom,leftX),0u);clearFrom=0u;
   if(pen==beforeStroke){pen=strokeBeforeCurve(pen,row,part.x,base,leftX,key);}
   if(pen!=beforeStroke){part.x=0u;}
   var joint=vec2u(0);
   if(start>=jointEnd&&!ambiguous&&mate!=0u&&singleFlanks(original)){
    let peer=intervals[mate-1u];
    let other=intervalKeys[mate-1u];
    if(other.x==key.x&&singleFlanks(peer)){
     joint=contactWord(row,key,original,peer,other,pen);
    }
   }
   if(joint.y!=0u){
    let next=spell(pen,row,piece(crownWord,i32(joint.x)));
    if(next>pen){
     pen=next;prevEnd=joint.y;covered=max(covered,prevEnd);
     jointKeys=vec4u(key,intervalKeys[mate-1u]);jointEnd=joint.y;
     clearFrom=prevEnd-1u;continue;
    }
   }
   let initialPen=pen;
   let firstMember=lengthOfRun;
   let pair=select((best.z>>6u)&1023u,0u,best.z==hollowWord);
   if(pair!=0u){best.z&=0xffff003fu;}
   var votes=0u;
   let room=limit-pen;
   if(pen<=leftX+5u||room>=leftWidth+rightWidth){
    let before=pen;
    pen=spell(pen,row,best.y);
    if(pen>before){
     let dst=contourSlot(slot);
     for(var t=2u;t<4u;t++){
      let stroke=history[strokeSlot(slot,t,false)];
      if(stroke.w!=0u&&all(stroke.xy==key)&&(history[dst][t]>>25u)==0u){history[dst][t]|=(best.y&63u)<<25u;votes|=1u<<(27u+t);}
     }
    }
   }
   if(best.z==hollowWord){
    // Ordinary strokes fill the space up to the right side of this rim.
    covered=min(prevEnd,leftX+leftWidth);
    pendingSide=best.w;pendingEnd=limit;
    continue;
   }
   if(best.z!=0u&&max(pen,best.z>>16u)+wordWidth(best.z&65535u)+rightWidth<=limit){
    pen=spell(pen,row,best.z);
   }
   if(pen<limit){
    let tail=clippedEnd(best.w,limit-pen);
    let width=wordWidth(tail);
    if(pen+width<=limit){
     let endX=(best.w>>16u)+rightWidth;
     let anchor=min(limit-width,max(width,endX)-width);
     pen=spell(pen,row,tail|(anchor<<16u));
    }
   }
   let members=lengthOfRun-firstMember;
   if(pair!=0u&&members>=2u&&members<=3u&&prevEnd<=view.extent.x){
    // Admit both native alternatives with the same visible demand.
    // No foreign stroke may be consumed by the shorter spelling.
    let adr=row*view.extent.z*24u+2u*firstMember;
    if(regions[adr].x>>16u==((best.y&63u)|32768u)&&regions[adr+2u*(members-1u)].x>>16u==((best.w&63u)|32768u)){
     let proof=(leftX<<12u)|(pair<<2u)|members;
     regions[adr+1u]=vec2u(votes|(c<<16u)|(prevEnd-1u),0xc0000000u|proof);
    }
   }
   if(pen!=initialPen){clearFrom=prevEnd-1u;}
   if(pen!=initialPen&&band>0u&&row>=rank){
    let envelope=vec4u(key,((row-rank)<<16u)|band,(prevEnd<<16u)|breadth);
    for(var col=c;col<view.extent.z&&col*16u<prevEnd;col++){
     history[curveCell(row*view.extent.z+col,false)]=envelope;
    }
   }
  }
  if(found||base+3u<covered){continue;}
  let none=vec2u(0xffffffffu);
  let keyA=select(none,bandA.xy,base+3u<bandA.z);
  let keyB=select(none,bandB.xy,base+3u<bandB.z);
  var hidden=0u;
  if(base+3u<max(bandA.z,bandB.z)){
   hidden=blankMarks(slot,part.xy,keyA,keyB,none);
    if((hidden&128u)!=0u){admissionTracks=(hidden>>8u)&15u;}
   if((hidden&1u)!=0u){part.x=0u;}
   if((hidden&2u)!=0u){part.y=0u;}
  }
  if((mask>>24u)!=0u&&seeds==0u&&hidden==0u&&pendingEnd==0u){
   let foot=terminalClaim(slot,mask>>24u,base);
   if(foot!=0u){
    // A zero-width seed is private to this row after the curve pass.
    intervals[foot-1u].y=terminal;intervals[foot-1u].z=lengthOfRun;
    terminal=foot;
   }
  }
  // A shallow crossing has one owner. Do not respell a hidden rim with it.
  // It also refuses any cell where a curve slice begins.
  if(seeds==0u&&(hidden&4u)==0u&&c+1u<view.extent.z&&(part.y==0u||(part.x==0u&&(part.y&65535u)==${id('_')}))&&any(history[(4u+u32(view.history.y))*view.extent.z*view.extent.w+slot].zw!=vec2u(0))){
   let chord=crossing(slot,c,pen);
   if(chord.x!=0u){
    pen=spell(pen,row,chord.x|(chord.y<<16u));clearFrom=0u;
    for(var j=0u;j<=chord.z;j++){
     // Keep only the emitted word as the horizontal vote. The two
     // independent local fits were never present in the displayed text.
     let dst=contourSlot(slot+j);
     history[dst].z=chord.x<<25u;history[dst].w=chord.x<<25u;
    }
    c+=chord.z;continue;
   }
  }
  // Only a lone right half can touch an interval starting in the next cell.
  if(part.x==0u&&part.y!=0u&&c+1u<view.extent.z){
   var adjacent=false;var tested=none;
   var starts=atomicLoad(&command[5u+slot])&63u;
   while(starts!=0u){
    let next=(slot+1u)*24u+firstTrailingBit(starts);starts&=starts-1u;
    // A word reserves this space. A blank only claims its own surface.
    // Measure reserves a start before curves can reject the rim.
    if(intervals[next].x==0u){continue;}
    if(intervals[next].y!=0u||intervals[next].z==0u){adjacent=true;break;}
    let owner=intervalKeys[next];
    if(all(owner==tested)){continue;}
    tested=owner;
    if((blankMarks(slot,vec2u(0u,part.y),keyA,keyB,owner)&2u)!=0u){adjacent=true;break;}
   }
   if(adjacent){continue;}
  }
  // No curve took this cell: its own marks go in, and so may a longer one.
  if(c==0u||c+1u==view.extent.z){history[linkCell(slot,false)].z|=1u<<19u;}
  if(any(part.xy!=vec2u(0))){
   clearFrom=0u;
   pen=place(pen,row,part.x,base);
   pen=place(pen,row,part.y,base+8u);
  }
 }
 // Right to left so an accepted change cannot shift an earlier candidate.
 while(terminal!=0u){
  let claim=intervals[terminal-1u];
  admitTerminal(row,claim);terminal=claim.y;
 }
}
`;
