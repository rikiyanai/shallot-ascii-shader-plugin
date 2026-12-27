// Which mark of the font follows the lines of a cell, and the curves that go
// over several cells.
import { chordOffset, glyphs, id, runOffset } from './font.js';
export const marks = `// Translate an 8x8 footprint without wrapping bits into adjacent rows.
fn shiftedFootprint(m:vec2u,delta:vec2i)->vec2u{
 let d=vec2u(abs(delta));
 if(any(d>=vec2u(8))){return vec2u(0);}
 let keep=vec2u(0x01010101u*(255u>>d.x));
 var v=select((m>>vec2u(d.x))&keep,(m&keep)<<vec2u(d.x),delta.x>=0);
 if(d.y==0u){return v;}
 let flip=delta.y<0;
 v=select(v,v.yx,flip);
 if(d.y>=4u){v=vec2u(0,v.x);}
 let b=(d.y%4u)*8u;
 if(b!=0u){
  let carry=select(v.x>>(32u-b),v.x<<(32u-b),flip);
  v=select(v<<vec2u(b),v>>vec2u(b),flip)|vec2u(0,carry);
 }
 return select(v,v.yx,flip);
}
// Transport native fit identities in mask columns, independently of which
// cell owns the destination. A stem has four possible positions per half.
// Other narrow shapes follow their half's centre. Never wrap an outgoing
// stroke back into the cell or borrow support across a protected opening.
fn carriedLanes(old:u32,dx:i32,support:vec2u)->vec2u{
 let first=old&63u;
 if(first!=0u&&first<=16u){
  return vec2u(select(0u,first,any(support!=vec2u(0))),0u);
 }
 var lanes=vec2u(0);
 let occupied=columns(support);
 for(var side=0u;side<2u;side++){
  let code=(old>>(6u*side))&63u;
  if(code<17u){continue;}
  let stem=code==17u||(code>=21u&&code<=23u);
  let index=select(2,select(0,i32(code)-20,code!=17u),stem);
  let x=i32(side)*4+index+dx;
  if(x<0||x>=8){continue;}
  let halfIndex=u32(x)/4u;
  let bitsHere=(occupied>>(4u*halfIndex))&15u;
  let column=u32(x)&3u;
  if(bitsHere==0u){continue;}
  if(stem){
   if((bitsHere&(1u<<column))==0u){continue;}
   lanes[halfIndex]=select(20u+column,17u,column==0u);
  }else if(lanes[halfIndex]==0u){lanes[halfIndex]=code;}
 }
 return lanes;
}
var<workgroup> occupiedRegion:u32;
var<workgroup> fitMasks:array<vec2u,32>;
fn preferredRun(a:u32,b:u32)->u32{
 let first=(a>>12u)&63u;let second=(b>>12u)&63u;
 if(first==0u){return second;}
 if(second==0u||first==second){return first;}
 let x=(a>>18u)&63u;let y=(b>>18u)&63u;
 return select(select(second,first,x>y),0u,x==y);
}
// Does the line of this cell leave through its top or foot as a slant that this
// cell draws, with its middle in the half next to the side where it comes in?
// Then its mark reaches over that side.
fn slantFrom(ports:u32,mine:u32,left:bool)->bool{
 let side=touching(select((ports>>8u)&255u,ports&255u,left),mine);
 for(var k=0u;k<2u;k++){
  let gate=(ports>>(16u+8u*k))&255u;
  if(side==0u||gate==0u){continue;}
  let across=select(8-centre(gate),centre(gate)+1,left);let along=select(centre(side)+1,8-centre(side),k==1u);
  let y=centre(side);
  if(across<3*along&&(y>=4)==(k==0u)&&(across-1)*abs(7-2*y)<7*select(max(1,y),max(1,7-y),k==1u)){return true;}
 }
 return false;
}
// The samples that a glyph touches, one sample to each side.
fn around(m:vec2u)->vec2u{
 let g=m|((m&vec2u(0xfefefefeu))>>vec2u(1))|((m&vec2u(0x7f7f7f7fu))<<vec2u(1));
 return g|(g<<vec2u(8))|(g>>vec2u(8))|vec2u(g.y<<24u,g.x>>24u);
}
@compute @workgroup_size(32) fn joinRuns(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
 let extent=view.extent.zw;
 let size=extent.x*extent.y;
 let slot=id.y*extent.x+id.x;
 let i=slot;
 let p=spans[size+i];
 let horiz=p.xy;let verts=p.zw;
 let h=horiz;let v=verts;let seen=h|v;
 // Empty regions still own receivers. Bypass every contour candidate
 // and neighbor fetch while preserving the same sparse tone evaluation.
 let saved=(4u+u32(view.history.y))*size+i;
 if(lane==0u){occupiedRegion=regions[i].y;}
 if(workgroupUniformLoad(&occupiedRegion)==0u){
  if(lane==0u){
   let open=any(evidence[i*4u+3u]!=vec2u(0));
   var tone=select(regionTone(id.xy,spans[i].z),0u,open);
   if(tone==0u&&!open){tone=surfaceMark(id.xy);}
   spans[i].z=tone;
   history[saved]=vec4u(0);
  }
  return;
 }
 let ports=regions[i].x;
 let strong=evidence[i*4u+2u];
 let gap=evidence[i*4u+3u];
 let open=any(gap!=vec2u(0));
 var l=0u;var r=0u;var t=0u;var b=0u;
 if(id.x>0u){l=touching(ports&255u,(regions[i-1u].x>>8u)&255u);}
 if(id.x+1u<extent.x){r=touching((ports>>8u)&255u,regions[i+1u].x&255u);}
 if(id.y>0u){t=touching((ports>>16u)&255u,regions[i-extent.x].x>>24u);}
 if(id.y+1u<extent.y){b=touching(ports>>24u,(regions[i+extent.x].x>>16u)&255u);}
 // A stroke may leave through a corner, into the diagonal cell. Its far port
 // is then that corner, provided the diagonal cell carries it on.
 if(lane==0u&&countOneBits(select(0u,1u,l!=0u)|select(0u,2u,r!=0u)|select(0u,4u,t!=0u)|select(0u,8u,b!=0u))==1u){
  for(var k=0u;k<2u;k++){
   let toRight=select(k==1u,l!=0u,(l|r)!=0u);
   let toBottom=select(k==1u,t!=0u,(t|b)!=0u);
   let q=vec2i(id.xy)+vec2i(select(-1,1,toRight),select(-1,1,toBottom));
   if(any(q<vec2i(0))||any(q>=vec2i(extent))){continue;}
   let row=select(3u,192u,toBottom);let col=select(3u,192u,toRight);
   let other=regions[u32(q.y)*extent.x+u32(q.x)].x;
   let mine=((ports>>select(0u,8u,toRight))&row)|((ports>>select(16u,24u,toBottom))&col);
   let next=((other>>select(8u,0u,toRight))&(195u^row))|((other>>select(24u,16u,toBottom))&(195u^col));
   if(mine==0u||next==0u){continue;}
   if((l|r)!=0u){let far=select(1u,128u,toBottom);if(toRight){r=far;}else{l=far;}}
   else{let far=select(1u,128u,toRight);if(toBottom){b=far;}else{t=far;}}
   break;
  }
 }
 // A steep line steps sideways too rarely for both cells to see it leave
 // through their seam. Each keeps half an upright, too short to draw. Ask for
 // the whole chord. Its rounding depends on the asking cell, so both cells ask
 // from both sides: they must agree, and read the same seam row.
 if(lane==0u&&!open&&(l|r)==0u&&(t!=0u)!=(b!=0u)){
  let top=t!=0u;let endX=centre((ports>>select(24u,16u,top))&255u);let left=endX<4;
  if(select(id.x+1u<extent.x,id.x>0u,left)){
   let other=i+select(1u,0xffffffffu,left);let seam=select(0x80808080u,0x01010101u,left);
   let mine=rowsOf(v&vec2u(seam));let across=spans[size+other].zw;let theirs=rowsOf(across&vec2u(0x81818181u^seam));
   let far=(regions[other].x>>select(16u,24u,top))&255u;
   if(mine!=0u&&theirs!=0u&&far!=0u&&(seamChord(id.xy,left,top,endX,v).z!=0||
      seamChord(vec2u(other%extent.x,id.y),!left,!top,centre(far),across).z!=0)){
    let row=1u<<((firstLeadingBit(select(theirs,mine,top))+firstTrailingBit(select(mine,theirs,top)))/2u);
    if(left){l=row;}else{r=row;}
   }
  }
 }
 let near=seen|((seen&vec2u(0xfefefefeu))>>vec2u(1))|((seen&vec2u(0x7f7f7f7fu))<<vec2u(1))|
   (seen<<vec2u(8))|(seen>>vec2u(8))|vec2u(seen.y<<24u,seen.x>>24u);
 let off=${glyphs.length * 20}u+lane*4u;
 var m=vec2u(font[off],font[off+1u]);
 var entry=i32(font[off+2u]|(font[off+3u]<<16u));
 // Select a line by its own tangent support. For stems permit independent
 // horizontal movement inside each half, even if the other half is crowded.
 var support=seen;
 var penalty=0;
 if(lane<=2u){support=horiz;}
 if(lane==3u){support=verts;}
 if(lane>=6u&&lane<=11u){
  let axis=m&vec2u(0x08080808u);
  support=(axis&verts)|((m&~axis)&horiz);
  if(bits(axis&verts)<2||bits(m&horiz)<2){penalty=14;}
 }
 // A wide diagonal can touch the top of one stem and the foot of the next.
 // Stacked level lines can touch every step of it. A real slant changes along
 // the row and down it, so it needs both directions.
 if((lane==4u||lane==5u||lane==15u)&&(bits(m&horiz)<3||bits(m&verts)<3)){penalty=14;}
 if(lane>=12u&&lane<=14u){penalty=12;}
 if(lane==18u||lane==19u||lane==29u||lane==30u){penalty=10;}
 if(lane>=20u&&lane<=22u){
  let shift=lane-19u;
  m=vec2u(0x01010101u)<<vec2u(shift);
  entry=i32(${id('|')}|((2u*shift-1u)<<16u));
  support=verts;
 }
 if(lane==16u){support=verts;m=vec2u(0x01010101u);entry=i32(${id('|')});}
 fitMasks[lane]=m;
 let rightMask=m<<vec2u(4);
 // Reward endpoints supported on both sides of the boundary, including
 // exits from a half-width glyph. Interior samples cannot vote as exits.
 let leftExit=rowsOf(m&vec2u(0x01010101u));
 let rightExit=rowsOf(select(rightMask,m,lane<16u)&vec2u(0x80808080u));
 let topExit=m.x&255u;let bottomExit=m.y>>24u;
 let lr=select(0,3,(leftExit&l)!=0u);
 let rr=select(0,3,(rightExit&r)!=0u);
 let leftBonus=lr+select(0,rr,lane<16u)+select(0,2,(topExit&t)!=0u)+select(0,2,(bottomExit&b)!=0u);
 let rightBonus=rr+select(0,2,((topExit<<4u)&t)!=0u)+select(0,2,((bottomExit<<4u)&b)!=0u);
 let leftScore=fit(m,support,near)-penalty+4*bits(m&strong)-20*bits(m&gap);
 let rightScore=fit(rightMask,support,near)-penalty+4*bits(rightMask&strong)-20*bits(rightMask&gap);
 scores[lane]=vec3i(leftScore+select(0,min(2,leftBonus),leftScore>=4),
  rightScore+select(0,min(2,rightBonus),rightScore>=4),entry);
 workgroupBarrier();
 if(lane!=0u){return;}
 let dst=contourSlot(i);
 let commonColumns=v.x&v.y;
 let four=commonColumns&(commonColumns>>16u);
 let uprights=(four&(four>>8u))&255u;
 // Multiple disjoint upright bands have independent half-width fits.
 // One full-height run cannot replace them just because its score ties.
 let bands=uprights&~(uprights<<1u);
 // A bent edge has no full column. Two edges that cross the cell on their own
 // samples stay two marks when both printed.
 var edges=Crossing(vec4i(0),vec4i(0),0u);
 if(!open&&t!=0u&&b!=0u){edges=crossingEdges(i,t,b);}
 // One mark for two edges, the same one in every row they share. Without any
 // evidence, or without a straight run on its own samples, nothing changes.
 var runner=2u;
 if(edges.choice!=0u&&edges.choice!=3u&&countOneBits(bands)<2u&&min(edges.left.z,edges.right.z)>0){
  let chosen=sharedEdge(i);
  if(chosen!=0u&&select(edges.left.z,edges.right.z,chosen==2u)==8){runner=chosen-1u;}
 }
 // The other edge is not drawn here, so its old fit, slope and spelling have no say.
 var votes=select(history[dst],vec4u(0),open);
 if(runner<2u){votes[1u-runner]=0u;}
 let wasH=preferredRun(votes.z,votes.w);
 let wasV=preferredRun(votes.x,votes.y);
 let heldH=wasH!=0u;let heldV=wasV!=0u;
 var result=spans[i];
 result.z=select(regionTone(id.xy,result.z),0u,open);
 // Geometry persists independently of the native spelling budget.
 // A rejected glyph cannot vote, but its surface still has continuity.
 history[saved]=select(vec4u(v,h),vec4u(0),open);
 let leftIDs=votes&vec4u(63u);
 let rightIDs=(votes>>vec4u(6u))&vec4u(63u);
 var full=vec3i(0);var left=vec3i(0);var rhs=vec3i(0);
 // A remembered lane must still have positive support. The margin is
 // one matched mask sample, never enough to override a protected gap.
 for(var i=0u;i<16u;i++){
  let w=scores[i];let n=scores[16u+i];
  let wide=w.x+select(0,4,w.x>0&&any(leftIDs==vec4u(i+1u)));
  let l=n.x+select(0,3,n.x>0&&any(leftIDs==vec4u(i+17u)));
  let r=n.y+select(0,3,n.y>0&&any(rightIDs==vec4u(i+17u)));
  if(wide>full.x){full=vec3i(wide,w.z,i32(i+1u));}
  if(l>left.x){left=vec3i(l,n.z,i32(i+17u));}
  if(r>rhs.x){rhs=vec3i(r,n.z,i32(i+17u));}
 }
 var pair=vec2u(0);var choice=0u;
 if(full.x>=max(4,left.x+rhs.x-select(5,17,bits(seen)>18))){
  pair.x=u32(full.y);choice=u32(full.z);
 }else{
  if(left.x>=4){pair.x=u32(left.y);choice=u32(left.z);}
  if(rhs.x>=4){pair.y=u32(rhs.y);choice|=u32(rhs.z)<<6u;}
 }
 // A run must actually span its two ports. Score connected alternatives
 // together with the independent fits before committing a single spelling.
 let nx=countOneBits(columns(h));let ny=countOneBits(rowsOf(v));
 // A slope leaves its cell at another height than it entered, so each port
 // must be narrow by itself. A line followed straight across needs no limit.
 // Shared ports continue across a seam. A complete local chord can
 // terminate on the seam itself, where the neighboring tile is empty.
 // Require direct directional support at BOTH ends for a local chord.
 var continuous=h&(h>>vec2u(1));
 continuous&=continuous>>vec2u(2);
 continuous&=continuous>>vec2u(4);
 let levels=rowsOf(continuous&vec2u(0x01010101u));
 let separate=(countOneBits(bands)>1u||edges.choice==3u)&&pair.x!=0u&&pair.y!=0u;
 let localH=levels!=0u&&(l==0u||r==0u);
 let localV=uprights!=0u&&(t==0u||b==0u);
 let level=follow(near,h,select(l,levels,localH),select(r,levels,localH),false);
 var fall=follow(near,v,select(t,uprights,localV),select(b,uprights,localV),true);
 if(runner<2u){fall=select(edges.left,edges.right,runner==1u);}
 let across=!open&&select(l!=0u&&r!=0u,level.z==8,localH)&&(level.x==level.y||level.w<=select(3,4,heldH))&&
  nx>=select(6u,5u,heldH)&&level.z>=select(7,5,heldH);
 let down=!open&&!separate&&select(t!=0u&&b!=0u,fall.z==8,localV)&&(fall.x==fall.y||fall.w<=select(3,4,heldV))&&
  ny>=select(6u,5u,heldV)&&fall.z>=select(7,5,heldV);
 // Both cells read the same shared port, so exactly one of them holds the
 // stroke's crossing of the row's middle and spells it.
 var corner=false;var owns=false;var slantX=0;var falling=false;var steep=false;var reachTall=false;
 var slim=false;
 // Columns a nearly level edge covers before it leaves through top or bottom.
 var tail=0;
 // A second stroke can add a third port. Keep the two that ink really joins.
 if(!open&&!across&&!down&&(l|r)!=0u&&(t|b)!=0u&&((l!=0u&&r!=0u)||(t!=0u&&b!=0u))){
  var most=6;var keep=0u;
  for(var k=0u;k<4u;k++){
   let side=select(l,r,(k&1u)!=0u);let end=select(t,b,k>=2u);
   if(side==0u||end==0u){continue;}
   let p0=vec2i(select(0,7,(k&1u)!=0u),centre(side));let p1=vec2i(centre(end),select(0,7,k>=2u));
   var hits=0;
   for(var j=0;j<8;j++){let q=vec2u((p0*(7-j)+p1*j+3)/7);hits+=i32((near[q.y/4u]>>((q.y%4u)*8u+q.x))&1u);}
   if(hits>most){most=hits;keep=k+1u;}
  }
  if(keep!=0u){if((keep-1u)%2u==0u){r=0u;}else{l=0u;}if(keep>2u){t=0u;}else{b=0u;}}
 }
 if(!open&&!across&&!down&&(l!=0u)!=(r!=0u)&&(t!=0u)!=(b!=0u)){
  let sideY=centre(select(r,l,l!=0u));let endX=centre(select(b,t,t!=0u));
  let reachX=select(8-endX,endX+1,l!=0u);let reachY=select(8-sideY,sideY+1,t!=0u);
  // Ink at the elbow means two edges of a box, not one slant.
  let ex=clamp(endX,0,7);let ey=u32(clamp(sideY,0,7));
  let short=min(reachX,reachY);
  let elbowBit=(ey%4u)*8u+u32(ex);
  let elbow=(select(seen[ey/4u],near[ey/4u],short>=3)>>elbowBit)&1u;
  let reach=max(reachX,reachY);
  corner=(short<2||elbow==0u)&&reachX<3*reachY&&bits(seen)<=3*reach+3;
  steep=reachY>=3*reachX;reachTall=reachY>=4;
  falling=(l!=0u)==(b!=0u);
  owns=(sideY>=4)==(t!=0u);
  // A wide port holds several edges, whose shared middle is on none of them.
  if(countOneBits(select(r,l,l!=0u))>3u||countOneBits(select(b,t,t!=0u))>3u){corner=false;}
  // A slanted chord cannot fill seven rows of one column. An upright that
  // does is a stroke of its own, whatever else reaches the two ports.
  if(reachX>=3&&((left.x>=24&&(left.y&65535)==i32(${id('|')}))||(rhs.x>=24&&(rhs.y&65535)==i32(${id('|')})))){corner=false;}
  // A slant covers the columns up to its exit and no more. A level edge that
  // goes on well past it, with an upright hanging from it, is a box corner.
  let hanging=countOneBits(rowsOf(v&(vec2u(0x01010101u)<<vec2u(u32(clamp(endX,0,7))))));
  let band=rowsOf(h);
  if(owns&&i32(nx)>=reachX+4&&hanging>=3u&&(band>>firstTrailingBit(band))<=3u){corner=false;}
  // A gentle edge covers several columns where it leaves. Its middle falls
  // short of the real exit, so judge a nearly level edge by the last one.
  let gate=select(b,t,t!=0u);
  let exit=select(8-i32(firstTrailingBit(gate)),i32(firstLeadingBit(gate))+1,l!=0u);
  if(corner&&!owns&&exit>=3*reachY){tail=exit;}
  // Intersect the chord with the middle of the 0..7 mask. Round the
  // signed displacement from centre, so mirrored chords stay mirrored.
  let sx=select(7,0,l!=0u);
  let toward=max(1,abs(sideY-select(0,7,b!=0u)));
  let offset=(2*sx-7)*toward+(endX-sx)*abs(7-2*sideY);
  let shift=(offset+sign(offset)*(toward/2))/toward;
  slantX=select(clamp(shift,-7,7),max(0,2*endX-1),steep);
  if(corner&&owns){
   let chord=seamChord(id.xy,l!=0u,t!=0u,endX,v);
   if(chord.z!=0){
    let dx=chord.y-chord.x;
    let mid=chord.x+chord.y;
    // Use the same native widths and centre as an unsplit vertical run.
    falling=dx>0;
    // A crossing carries its glyph on the matched fragment, but must
    // never vote for an entire upright run in the neighboring region.
    var prior=wasV;
    if(prior==0u&&view.history.x>0){
     let track=u32(endX)/4u;
     let tag=sourceStroke(i,track,history[linkCell(i,false)][track]);
     if(tag!=0u){
      let old=(tag-1u)/4u;let t=(tag-1u)%4u;
      let glyph=history[(3u-u32(view.history.y))*size+old][t]&65535u;
      if(glyph==${id('|')}){prior=38u;}
      if(glyph==${id('/')}){prior=39u;}
      if(glyph==${id('＼')}){prior=40u;}
     }
    }
    let limits=leanLimits(prior);
    steep=dx>=limits.x&&dx<=limits.y;
    reachTall=true;
    slim=dx<limits.x&&dx> -6;
    slantX=select(select(clamp(mid-7,-7,7),mid-3,slim),mid-1,steep);
   }
  }
 }
 let localScore=select(left.x+rhs.x,full.x,choice>0u&&choice<=16u);
 let acrossScore=select(-1,6*i32(nx)+bits(h)-bits(v&~h)+select(0,4,heldH),across);
 let downScore=select(-1,6*i32(ny)+bits(v)-bits(h&~v)+select(0,4,heldV),down);
 let runScore=max(acrossScore,downScore);
 let mode=select(select(0u,select(2u,1u,acrossScore>downScore),runScore>=localScore),3u,corner);
 let now=history[linkCell(i,false)];
 let before=edgeSpelling(i,mode,now,open,runner);
 history[dst]=select(history[dst],vec4u(0),open)&vec4u(0x7e000000u);
 var winner=mode;var patience=0u;var slopeSettled=false;
 {
  // Two half-cell fits may see the same vertical ridge. Merge only a
  // connected cluster, keeping separated columns and their opening intact.
  let cm=columns(v);
  if(!open&&(pair.x&65535u)==${id('|')}&&(pair.y&65535u)==${id('|')}&&cm!=0u){
   let k=cm>>firstTrailingBit(cm);
   if(k<=7u&&(k&(k+1u))==0u){
    pair.x=${id('|')}|(u32(centre(cm)*2)<<16u);pair.y=0u;
   }
  }
  if(winner==1u){
   let y=(level.x+level.y)/2;
   let dy=level.y-level.x;
   let hold=heldSlope(dy,before);
   patience=hold.y;slopeSettled=hold.z!=0u;
   if(hold.x!=0u){
    // A tracked line keeps its height glyph until it clears the threshold by
    // one mask row, so fitting noise at the limit does not alternate glyphs.
     let was=select(select(select(0u,${id('─')},wasH==33u),${id('￣')},wasH==34u),${id('＿')},wasH==35u);
    let high=y<=select(select(1,0,was==${id('─')}),2,was==${id('￣')});
    let low=y>=select(select(6,7,was==${id('─')}),5,was==${id('＿')});
    pair.x=select(select(${id('─')},${id('￣')},high),${id('＿')},low);
   }else{pair.x=select(${id('／')},${id('＼')},dy>0);}
   pair.y=0u;
  }else if(winner==3u){
   pair=vec2u(0);
   if(steep){if(owns&&reachTall){pair.x=${id('|')}|(bitcast<u32>(slantX)<<16u);}}
   else if(slim){pair.x=${id('/')}|(bitcast<u32>(slantX)<<16u);}
   else if(owns){pair.x=select(${id('／')},${id('＼')},falling)|(bitcast<u32>(slantX)<<16u);}
  }else if(winner==2u){
   let dx=fall.y-fall.x;
   var x=fall.x+fall.y;
   if(runner<2u){x=edgeMiddle(edgePath(i,runner));}
   pair.y=0u;
   // The native backslash falls a whole cell. Below half of that an upright
   // through the middle stays closer to the line; '/' is half as wide.
   // Like the height glyphs, a tracked upright or slant keeps its glyph until
   // the lean clears the threshold by one mask column.
   let limits=leanLimits(wasV);let lo=limits.x;let hi=limits.y;
   if(dx>=lo&&dx<=hi){pair.x=${id('|')}|(u32(max(0,x-1))<<16u);}
   else if(dx<=-6){pair.x=${id('／')};}
   else if(dx<lo){pair.x=${id('/')}|(u32(clamp(x-3,0,8))<<16u);}
   else{pair.x=${id('＼')};}
  }
 }
 // A nearly level edge can cross a mask row on its way out of the cell. Each
 // row then holds half of it and no level mark fits. Draw it where it leaves.
 if(!open&&all(pair==vec2u(0))&&(tail!=0||(winner==0u&&countOneBits(columns(v&~h))==0u))){
  let top=select(h.y==0u&&(h.x&0xffff0000u)==0u,t!=0u,tail!=0);
  let foot=h.x==0u&&(h.y&0xffffu)==0u;
  let span=columns(h);let first=firstTrailingBit(span);let last=firstLeadingBit(span);
  let wide=countOneBits(span);let fromLeft=first==0u;
  let outer=select(h.y>>24u,h.x,top)&255u;let inner=select(h.y>>16u,h.x>>8u,top)&255u;
  let slopes=(top||foot)&&fromLeft!=(last==7u)&&last-first+1u==wide&&bits(h)<=i32(wide)+1&&
   ((inner>>select(7u,0u,fromLeft))&1u)!=0u&&((outer>>select(first,last,fromLeft))&1u)!=0u;
  let mark=select(${id('＿')},${id('￣')},top);
  if(select(select(0,i32(wide),slopes),tail,tail!=0)>=select(6,5,before.x>>16u==mark)){
   pair.x=mark;choice=select(3u,2u,top);winner=0u;
  }
 }
 // A transient local winner may change the spelling of an otherwise stable
 // run. Reuse its old spelling once, but only with positive current support.
 // Record the pending choice so a persistent new winner takes over next time.
 {
  let old=vec2u(before.x>>16u,before.y>>16u);
  let ids=pair&vec2u(65535u);let key=1u+(7u*ids.x+13u*ids.y)%15u;var waiting=0u;
  // The crossing has one geometric owner. A hold in the other cell would
  // draw a duplicate, or revive an upright that has become too short.
  let sameRun=mode==2u&&old.x==0u&&old.y==ids.x&&ids.y==0u;
  if(!open&&mode!=3u&&!sameRun&&!slopeSettled&&any(old!=vec2u(0))&&any(old!=ids)&&(before.z>>28u)!=key){
   var best=vec2i(3);var kept=vec2u(0);var fits=vec2u(0);
   for(var k=0u;k<16u;k++){
    let w=scores[k];let n=scores[16u+k];
    let wideID=u32(w.z)&65535u;let halfID=u32(n.z)&65535u;
    if(old.y==0u&&wideID==old.x&&w.x>best.x){best.x=w.x;kept.x=u32(w.z);fits.x=k+1u;}
    if(halfID==old.x&&n.x>best.x){best.x=n.x;kept.x=u32(n.z);fits.x=k+17u;}
    if(halfID==old.y&&n.y>best.y){best.y=n.y;kept.y=u32(n.z);fits.y=k+17u;}
   }
   if((old.x==0u||fits.x!=0u)&&(old.y==0u||fits.y!=0u)){
    pair=kept;waiting=key;choice=fits.x|(fits.y<<6u);
    let flat=old.x==${id('─')}||old.x==${id('￣')}||old.x==${id('＿')};
    // Only a current run has two valid endpoints. A held level mark
    // without those endpoints must use its own successful fit mask.
    winner=select(0u,1u,flat&&mode==1u);
   }
  }
  history[linkCell(i,false)]=vec4u((now.xy&vec2u(65535u))|((pair&vec2u(65535u))<<vec2u(16u)),(now.z&65535u)|(waiting<<28u)|(patience<<22u),now.w);
 }
 // Store only the orientation and spelling actually supported by each
 // fragment. An opening invalidates both the preference and the mask.
 if(!open&&any(pair!=vec2u(0))){
  var crossing=vec2u(0);
  if(winner==3u){
   // The signed start can lie in the neighboring region. Keep only the
   // portion of the native glyph covered by this region's current mask.
   if(steep||slim){
    let origin=select(slantX,clamp(slantX+1,0,14),steep);
    crossing=shiftedFootprint(fitMasks[select(17u,16u,steep)],vec2i(i32(floor(f32(origin)*0.5)),0));
   }
   else{
    let offset=${chordOffset}u+2u*u32(select(7,22,falling)+slantX);
    crossing=vec2u(font[offset],font[offset+1u]);
   }
  }else if(winner==1u||winner==2u){
   let ends=vec2u(select(level.xy,fall.xy,winner==2u));
   let offset=${runOffset}u+2u*(select(0u,64u,winner==2u)+ends.x*8u+ends.y);
   crossing=vec2u(font[offset],font[offset+1u]);
  }
  for(var t=0u;t<4u;t++){
   let idx=strokeSlot(i,t,false);
   let record=history[idx].w;
   if(record==0u){continue;}
   let side=(record>>3u)&1u;
   var glyph=pair.x&65535u;
   var code=0u;var component=0u;
   let support=fragment(select(v,h,t>=2u),t);
   if(winner!=0u&&all((crossing&support)==vec2u(0))){continue;}
   if(winner==2u&&runner<2u&&t<2u&&t!=runner){continue;}
   if(winner==0u){
    let wide=choice>0u&&choice<=16u;
    if(!wide){glyph=pair[side]&65535u;component=side;}
    if(glyph!=0u){
     let fitID=select((choice>>(6u*side))&63u,choice,wide);
     if(fitID>0u){
      let footprint=fitMasks[fitID-1u]<<vec2u(select(4u*side,0u,wide));
      if(any((footprint&support)!=vec2u(0))){code=fitID;}
     }
    }
   }else if(winner==1u&&t>=2u){
    code=select(select(select(36u,33u,glyph==${id('─')}),34u,glyph==${id('￣')}),35u,glyph==${id('＿')});
   }else if(winner==2u&&t<2u){
    code=select(select(select(41u,38u,glyph==${id('|')}),39u,glyph==${id('/')}),40u,glyph==${id('＼')});
   }else if(winner==3u){
    code=42u;
   }
   // A crossing horizontal sample may touch a stem's pixels, but it
   // cannot own that stem or supply its motion to any later pass.
   if(code!=0u&&(t<2u||glyph!=${id('|')})){
    history[idx].w=record|(code<<25u);
    history[dst][t]|=glyph|(component<<16u);
   }
  }
 }
 // Beyond the side of the page nothing is known. A level line that reaches it
 // may go on there, so the row may print a longer mark in the first and the last
 // cell. It is only an offer: the fit of this cell and all it remembers stay.
 // A steeper line leaves the row there, so it gets none.
 // It must touch every contour sample that the fit touches and one more. No slant
 // of the next cell may reach in here, and no upright edge may end here: that
 // covers three rows of a column where a level line covers two.
 // A line that comes in waits one page, so no longer mark shows for one page only:
 // the page before must have had a level mark or an offer in this cell too.
 if(!open&&mode==0u&&winner==0u&&(t|b)==0u&&(id.x==0u||id.x+1u==extent.x)){
  let lead=select(l,ports&255u,id.x==0u);
  let trail=select(r,(ports>>8u)&255u,id.x+1u==extent.x);
  let run=follow(near,h,lead,trail,false);
  let drop=run.y-run.x;let y=(run.x+run.y)/2;
  let long=select(select(0u,2u,y<=1),1u,y>=6);
  let whole=choice<=16u;
  let one=select(vec2u(0),fitMasks[(choice-1u)&31u],whole&&choice!=0u)|select(vec2u(0),fitMasks[((choice&63u)-1u)&31u],!whole&&pair.x!=0u&&(choice&63u)!=0u);
  let fitted=one|select(vec2u(0),fitMasks[((choice>>6u)-1u)&31u]<<vec2u(4),!whole&&pair.y!=0u&&(choice>>6u)!=0u);
  let beside=slantFrom(regions[select(i-1u,i+1u,id.x==0u)].x,select(ports,ports>>8u,id.x==0u)&255u,id.x==0u);
  let upright=v&vec2u((v.x>>8u)|(v.y<<24u),v.y>>8u)&vec2u((v.x>>16u)|(v.y<<16u),v.y>>16u);
  if(!beside&&abs(drop)<=3&&all(upright==vec2u(0))&&lead!=0u&&trail!=0u&&(run.x==run.y||run.w<=3)&&nx>=6u&&run.z>=7&&
   any((seen&around(fitMasks[long])&~around(fitted))!=vec2u(0))&&all((seen&around(fitted)&~around(fitMasks[long]))==vec2u(0))){
   let past=history[linkCell(i,true)];let marks=past.xy>>vec2u(16);
   let known=view.history.x==0||((past.z>>16u)&7u)!=0u||any(marks==vec2u(${id('─')}))||any(marks==vec2u(${id('＿')}))||any(marks==vec2u(${id('￣')}));
   history[linkCell(i,false)].z|=((long+1u)|select(16u,0u,known))<<16u;
  }
 }
 spans[i]=vec4u(pair,result.zw);
}
`;
