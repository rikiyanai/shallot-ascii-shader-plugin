// Native contour layout needs four pixels of clearance on either side of a
// geometric anchor. Five positions could not move a 16px slant at 35 back to
// 32, so its following dash at 48 pushed an entire touching run to 51.
export const rowRadius = 4;
export const rowStates = 2 * rowRadius + 1;
const minimumGap = -2 * rowRadius;
const maximumGap = 40 + 2 * rowRadius;
export const rowTransitions = new Uint32Array((maximumGap - minimumGap + 1) * rowStates);
for (let gap = minimumGap; gap <= maximumGap; gap++) {
    for (let to = 0; to < rowStates; to++)
        for (let from = 0; from < rowStates; from++) {
            const n = gap + to - from;
            if (n >= 0 && n >= 11 * (n % 5))
                rowTransitions[(gap - minimumGap) * rowStates + to] |= 1 << from;
        }
}
// Compile the fixed nine-state recurrence once. Constant component writes
// avoid dynamically indexing vectors and packed paths inside every row mark.
const advances = Array.from({ length: rowStates }, (_, k) => {
    const component = k < 4 ? 'low.' + 'xyzw'[k] : k < 8 ? 'high.' + 'xyzw'[k - 4] : 'tail';
    return `{
 let prior=rowPredecessor(gap,${k}u,cost);
 path.${k < 8 ? 'x' : 'y'}|=(prior&15u)<<${4 * (k % 8)}u;
 let px=x+${k - rowRadius};
 let delta=2*abs(px-anchor)+select(0,16,axial&&abs(px-goal)>1)+abs(px-goal)+select(0,12,remember&&px!=anchor);
 let rank=select(inf,min(inf,(prior&~15u)+u32(delta)*16u+${k}u),px>=0&&px+i32(width)<=i32(extent));
 next.${component}=rank;best=min(best,rank);
 }`;
}).join('\n');
// Costs carry their own predecessor index in four low bits. The nine-state
// contour lattice is independent of the five-state, separated tone lattice.
export const rowLayout = (offset) => `
fn layoutCentre(goal:u32,fallback:u32)->u32{
 return clamp(goal,fallback-min(${rowRadius}u,fallback),fallback+${rowRadius}u);
}
struct RowCosts {low:vec4u,high:vec4u,tail:u32}
fn rowPredecessor(gap:i32,state:u32,cost:RowCosts)->u32{
 let inf=0x0fffffffu;
 let allowed=font[${offset}u+u32(clamp(gap+8,0,56))*9u+state];
 let a=select(vec4u(inf),cost.low,(vec4u(allowed)&vec4u(1,2,4,8))!=vec4u(0));
 let b=select(vec4u(inf),cost.high,(vec4u(allowed)&vec4u(16,32,64,128))!=vec4u(0));
 let c=select(inf,cost.tail,(allowed&256u)!=0u);
 let v=min(a,b);
 return min(c,min(min(v.x,v.y),min(v.z,v.w)));
}
struct RowStep {cost:RowCosts,path:vec2u,winner:u32}
fn rowAdvance(gap:i32,x:i32,anchor:i32,goal:i32,width:u32,extent:u32,axial:bool,remember:bool,cost:RowCosts)->RowStep{
 let inf=0x0fffffffu;
 var next=RowCosts(vec4u(inf),vec4u(inf),inf);
 var path=vec2u(0);var best=inf;
 ${advances}
 return RowStep(next,path,best&15u);
}
`;
// Current projected uprights and their validated prior positions are row-layout
// concerns. Keep their shared-axis decision separate from contour admission.
export function uprightAxes(glyph) {
    return `// Only placed uprights share history. The raw span of a mark that a curve
// hides still proves that the current edge continues through its row.
fn hasUpright(row:u32,goal:i32)->u32{return findUpright(row,goal,true);}
fn findUpright(row:u32,goal:i32,placed:bool)->u32{
 let cols=view.extent.z;
 let centre=min(cols-1u,u32(max(0,goal))/16u);
 let last=min(cols-1u,centre+1u);
 for(var col=centre-min(1u,centre);col<=last;col++){
  let pair=spans[row*cols+col].xy;
  for(var side=0u;side<2u;side++){
   let entry=pair[side];
   if((entry&65535u)!=${glyph}||(placed&&spans[cols*view.extent.w+row*cols+col][side+2u]==0u)){continue;}
   let x=max(0,i32(col*16u+side*8u)+(bitcast<i32>(entry)>>16u));
   // Signed offsets may put the demand across a 16px cell boundary.
   if(abs(x-goal)>1){continue;}
   return 2u*(row*cols+col)+side+1u;
  }
 }
 return 0u;
}
fn hasStrokeData(slot:u32)->bool{
 let edge=contourSlot(slot);
 if(history[edge].x!=0u||history[edge].y!=0u){return true;}
 // Tone writes the fourth link component during rows. Neighbor validation
 // reads only immutable vertical links, never that current tone offset.
 let links=linkCell(slot,false);
 if((history[links].x&65535u)!=0u||(history[links].y&65535u)!=0u){return true;}
 for(var t=0u;t<4u;t++){
  if(any(history[strokeSlot(slot,t,false)]!=vec4u(0))){return true;}
 }
 return false;
}
// Missing correspondence is usable only inside a current joint, with a real
// emitted upright on its transported rows with the same owner/path. A failed active
// link never enters this fallback.
fn jointPositionQuality(tag:u32,slot:u32,track:u32,depth:f32,projected:vec2f)->f32{
 if(tag==0u){return 0.0;}
 let cols=view.extent.z;let size=cols*view.extent.w;
 let beforeSlot=(tag-1u)/4u;let beforeTrack=(tag-1u)%4u;
 if(beforeSlot>=size||beforeTrack>=2u||(track&2u)!=(beforeTrack&2u)||abs(i32(beforeSlot/cols)-i32(slot/cols))>1||abs(i32(beforeSlot%cols)-i32(slot%cols))>1){return 0.0;}
 let now=history[strokeSlot(slot,track,false)];let before=history[strokeSlot(beforeSlot,beforeTrack,true)];
 if((before.w>>31u)==0u||any(before.xy!=now.xy)||((before.w^now.w)&0x01fffe00u)!=0u){return 0.0;}
 let oldDepth=bitcast<f32>(before.z);
 if(!(abs(oldDepth-depth)<=depthTolerance(oldDepth,0.012))){return 0.0;}
 let pixel=strokePixel(slot,now);
 let delta=abs(projected-strokePixel(beforeSlot,before));
 if(select(delta.x,delta.y,track>=2u)>5.0){return 0.0;}
 let currentMask=fragment(history[(4u+u32(view.history.y))*size+slot].xy,track);
 let priorMask=fragment(history[(5u-u32(view.history.y))*size+beforeSlot].xy,beforeTrack);
 let origin=vec2i(i32(slot%cols)*16,i32(slot/cols)*17);
 let beforeOrigin=vec2i(i32(beforeSlot%cols)*16,i32(beforeSlot/cols)*17);
 let motion=vec2i(round(pixel-projected));
 let localBefore=vec2u(before.w&15u,(before.w>>4u)&31u);
 let moved=strokeFootprint(priorMask,localBefore,beforeOrigin-origin+motion).mask;
 let hits=bits(currentMask&moved);
 if(hits==0||(history[(3u-u32(view.history.y))*size+beforeSlot][beforeTrack]&65535u)!=${glyph}){return 0.0;}
 let normal=select(delta.x,delta.y,track>=2u);
 return 64.0*f32(hits)/f32(bits(currentMask|moved))+25.0-normal*normal;
}
fn uprightEvidence(row:u32,goal:i32,span:u32,correspondence:vec2u,ownOnly:bool)->vec3i{
 let cols=view.extent.z;
 let size=cols*view.extent.w;
 var above=0u;var below=0u;
 // The current shape of a hidden row keeps the joint. Its history is not read.
 if(row>0u){above=findUpright(row-1u,goal,false);}
 if(row+1u<view.extent.w){below=findUpright(row+1u,goal,false);}
 // Visible neighboring spans establish a geometric joint. A hidden span
 // establishes continuity only for this same live edge. Neither grants
 // permission to transfer another owner's historical position.
 for(var j=0u;j<2u;j++){
  let other=select(above,below,j==1u);
  if(other!=0u&&spans[size+(other-1u)/2u][((other-1u)&1u)+2u]==0u&&!sameCurrentAxis(span,other)){
   if(j==0u){above=0u;}else{below=0u;}
  }
 }
 if(above==0u&&below==0u){return vec3i(goal,0,0);}
 if(view.history.x==0){return vec3i(goal,1,0);}
 // Missing metadata cannot stand in for a rejected current fragment.
 if(correspondence.x==0u&&(view.history.w>1.0||hasStrokeData((span-1u)/2u))){return vec3i(goal,1,0);}
 // Current projected spans establish the joint, even without motion records.
 // Where stroke records exist, retain their owner/path/motion validation.
 // Never read another row's current settled output.
 var best=vec2i(goal,3);
 // The own correspondence is already validated. Try it first so an exact
 // geometric target avoids validating neighboring history unnecessarily.
 let candidates=vec3u(span,above,below);
 for(var j=0u;j<select(3u,1u,ownOnly);j++){
  if(candidates[j]==0u){continue;}
  let candidate=candidates[j] - 1u;
  if(j>0u&&spans[size+candidate/2u][(candidate&1u)+2u]==0u){continue;}
  let slot=candidate/2u;let side=candidate&1u;
  var stroke=correspondence;
  if(j!=0u){
   stroke=uprightCorrespondence(candidates[j]);
   // Projected alignment alone cannot authorize a transfer between
   // surfaces. Both endpoints must belong to the same current edge.
   if((stroke.x==0u)!=(correspondence.x==0u)){continue;}
   if(stroke.x!=0u){
    let a=history[strokeSlot((span-1u)/2u,(correspondence.x-1u)%4u,false)];
    let b=history[strokeSlot(slot,(stroke.x-1u)%4u,false)];
    if(any(a.xy!=b.xy)||((a.w^b.w)&0x01fffe00u)!=0u){continue;}
   }
  }
  if(stroke.x==0u&&hasStrokeData(slot)){continue;}
  let track=select(0u,(stroke.x-1u)%4u,stroke.x!=0u);
  let link=select(0u,history[linkCell(slot,false)][track],stroke.x!=0u);
  let origin=stroke.y;
  if(origin==0u&&(link&65535u)!=0u){continue;}
  var depth=0.0;var projectedPixel=vec2f(0);
  var firstRow=select(slot/cols,((origin-1u)/4u)/cols,origin!=0u);
  var lastRow=firstRow;
  if(stroke.x!=0u&&origin==0u){
   let record=history[strokeSlot(slot,track,false)];
   let pixel=strokePixel(slot,record);
   let old=projectStroke(pixel,bitcast<f32>(record.z));
   if(!(old.w>0)){continue;}
   let xy=pixelOf(old);
   if(!all(xy>=vec2f(0))||!all(xy<vec2f(view.extent.xy))){continue;}
   let motion=round(pixel-xy);
   if(any(abs(motion)>vec2f(3))){continue;}
   depth=old.z/old.w;projectedPixel=xy;
   // Transport this row's footprint before choosing previous rows. A
   // three-pixel turn can move its ink across a 17px row seam.
   let y=i32(slot/cols)*17-i32(motion.y);
   firstRow=u32(max(0,y))/17u;
   lastRow=u32(min(i32(view.extent.y)-1,y+16))/17u;
  }
  var candidateBest=vec2i(goal,3);var supportBest=0.0;
  let last=min(i32(view.extent.x)-1,goal+2);
  for(var oldRow=firstRow;oldRow<=lastRow;oldRow++){
   let line=(7u-u32(view.history.y))*size+oldRow*cols;
   let tags=(21u-u32(view.history.y))*size+oldRow*cols;
   for(var b=u32(max(0,goal-2));i32(b)<=last;b=(b/4u+1u)*4u){
    let before=history[line+b/16u][(b%16u)/4u];
    let savedTag=history[tags+b/16u][(b%16u)/4u];
    let x=i32(before&65535u);let distance=abs(x-goal);
    if(before>>16u!=${glyph}||distance>=3){continue;}
    var quality=select(0.0,1.0,(stroke.x==0u&&savedTag==0u)||(savedTag==origin&&origin!=0u));
    if(stroke.x!=0u&&origin==0u){
     quality=jointPositionQuality(savedTag,slot,track,depth,projectedPixel);
    }
    if(quality<=0.0){continue;}
    // Match the fragment before choosing its native position. A one-pixel
    // seam overlap cannot replace a much stronger match in the other row.
    if(quality>supportBest||(quality==supportBest&&(distance<candidateBest.y||(distance==candidateBest.y&&x<candidateBest.x)))){
     supportBest=quality;candidateBest=vec2i(x,distance);
    }
   }
  }
  // Neighboring current rows still share their nearest supported position.
  if(candidateBest.y==0){return vec3i(goal,1,1);}
  if(candidateBest.y<best.y||(candidateBest.y==best.y&&candidateBest.x<best.x)){best=candidateBest;}
 }
 return vec3i(best.x,1,i32(best.y<3));
}

fn currentAxisGoal(tag:u32)->i32{
 let slot=(tag-1u)/2u;let side=(tag-1u)&1u;
 return max(0,i32((slot%view.extent.z)*16u+side*8u)+(bitcast<i32>(spans[slot][side])>>16u));
}

// Identify the current stroke before consulting history. A previous match
// cannot choose between two current owners that happen to emit the same glyph.
// Bit zero is admission, the next four bits retain its surviving tracks.
// A hidden raw span has no admission claim and is current shape only.
fn uprightTracks(span:u32)->u32{
 let slot=(span-1u)/2u;let side=(span-1u)&1u;
 let claim=spans[view.extent.z*view.extent.w+slot][side+2u];
 return select(15u,claim>>1u,claim!=0u);
}
fn currentUpright(span:u32)->u32{
 let slot=(span-1u)/2u;let component=(span-1u)&1u;
 let goal=u32(currentAxisGoal(span));let edge=contourSlot(slot);let allowed=uprightTracks(span);
 var first=0u;
 for(var j=0u;j<2u;j++){
  let track=j^((goal>>3u)&1u);
  if((allowed&(1u<<track))==0u||(history[edge][track]&0x1ffffu)!=(${glyph}u|(component<<16u))||!presentStroke(slot,track)){continue;}
  let tag=slot*4u+track+1u;
  if(first!=0u){
   let a=history[strokeSlot(slot,(first-1u)%4u,false)];
   let b=history[strokeSlot(slot,track,false)];
   if(any(a.xy!=b.xy)||((a.w^b.w)&0x01fffe00u)!=0u){return 0u;}
  }else{first=tag;}
 }
 return first;
}
fn uprightCorrespondence(span:u32)->vec2u{
 let tag=currentUpright(span);
 if(tag==0u){return vec2u(0);}
 // Ownership is now fixed by current data. History may select a matched
 // fragment of that same owner/path, preserving valid half-cell crossings.
 let slot=(span-1u)/2u;let component=(span-1u)&1u;
 let goal=currentAxisGoal(span);let edge=contourSlot(slot);let allowed=uprightTracks(span);
 var first=vec2u(tag,0u);var best=3;
 for(var j=0u;j<2u;j++){
  let t=j^((u32(goal)>>3u)&1u);
  if((allowed&(1u<<t))==0u||(history[edge][t]&0x1ffffu)!=(${glyph}u|(component<<16u))||!presentStroke(slot,t)){continue;}
  let link=history[linkCell(slot,false)][t];let origin=sourceStroke(slot,t,link);
  if(origin==0u){continue;}
  let candidate=vec2u(slot*4u+t+1u,origin);
  if(first.y==0u){first=candidate;}
  let distance=emittedUprightDistance(origin,goal,link);
  if(distance<best){best=distance;first=candidate;}
 }
 return first;
}
// A visible glyph can still belong to a fully validated surviving fragment
// when another current owner overlaps it. This local placement exception never
// supplies a hidden neighbor, a shared-axis vote, or an unlinked fallback.
fn placedUprightCorrespondence(span:u32)->vec3u{
 let unique=uprightCorrespondence(span);
 if(unique.x!=0u){return vec3u(unique,0u);}
 let slot=(span-1u)/2u;let component=(span-1u)&1u;
 let allowed=uprightTracks(span);let goal=currentAxisGoal(span);
 if(spans[view.extent.z*view.extent.w+slot][component+2u]==0u){return vec3u(0);}
 var chosen=vec2u(0);var best=3;var live=0u;
 for(var j=0u;j<2u;j++){
  let t=j^((u32(goal)>>3u)&1u);
  if((allowed&(1u<<t))==0u||(history[contourSlot(slot)][t]&0x1ffffu)!=(${glyph}u|(component<<16u))||!presentStroke(slot,t)){continue;}
  if(live==0u){live=slot*4u+t+1u;}
  let link=history[linkCell(slot,false)][t];let origin=sourceStroke(slot,t,link);
  if(origin==0u){continue;}
  let distance=emittedUprightDistance(origin,goal,link);
  if(distance<best){best=distance;chosen=vec2u(slot*4u+t+1u,origin);}
 }
 if(chosen.x==0u){return vec3u(live,0u,2u);}
 return vec3u(chosen,1u);
}
// Two halves may both match the same current owner/path. Prefer the one that
// actually produced the old native glyph, within the unchanged two-pixel hold.
fn emittedUprightDistance(origin:u32,goal:i32,link:u32)->i32{
 let cols=view.extent.z;let size=cols*view.extent.w;
 let row=((origin-1u)/4u)/cols;let old=(7u-u32(view.history.y))*size+row*cols;
 let tags=(21u-u32(view.history.y))*size+row*cols;
 let dx=i32(link&63u)-16;var best=3;
 for(var way=0u;way<select(1u,2u,dx!=0);way++){
  let centre=goal-select(dx,0,way==1u);let limit=min(i32(view.extent.x)-1,centre+2);
  for(var b=u32(max(0,centre-2));i32(b)<=limit;b=(b/4u+1u)*4u){
   let prior=history[old+b/16u][(b%16u)/4u];let held=i32(prior&65535u);
   let pos=select(held+dx,held,abs(held-goal)<3);
   if(prior>>16u==${glyph}u&&history[tags+b/16u][(b%16u)/4u]==origin){best=min(best,abs(pos-goal));}
  }
 }
 return best;
}
fn sameCurrentAxis(a:u32,b:u32)->bool{
 if(b==0u){return false;}
 let ga=currentAxisGoal(a);let gb=currentAxisGoal(b);
 if(abs(ga-gb)>1){return false;}
 let sa=(a-1u)/2u;let sb=(b-1u)/2u;
 var strokes=vec2u(0);
 for(var j=0u;j<2u;j++){strokes[j]=currentUpright(select(a,b,j==1u));}
 let ca=strokes.x;let cb=strokes.y;
 if(ca==0u||cb==0u){
  return ca==0u&&cb==0u&&!hasStrokeData(sa)&&!hasStrokeData(sb);
 }
 let ra=history[strokeSlot(sa,(ca-1u)%4u,false)];
 let rb=history[strokeSlot(sb,(cb-1u)%4u,false)];
 return all(ra.xy==rb.xy)&&((ra.w^rb.w)&0x01fffe00u)==0u;
}
fn axisNeighbor(tag:u32,row:u32)->u32{
 let other=hasUpright(row,currentAxisGoal(tag));
 if(other==0u){return 0u;}
 let ownRow=((tag-1u)/2u)/view.extent.z;
 // Mutual choices prevent two nearby axes from writing the same member.
 if(hasUpright(ownRow,currentAxisGoal(other))!=tag||!sameCurrentAxis(tag,other)){return 0u;}
 return other;
}
// Admission has resolved curve ownership. The z/w eligibility flags remain
// immutable while axes writes x/y decisions in this already freed plane.
fn publishAdmittedUprights(row:u32,length:u32){
 let cols=view.extent.z;let size=cols*view.extent.w;
 let base=row*cols*24u;
 for(var j=0u;j<length;j++){
  let entry=regions[base+2u*j];let seed=regions[base+2u*j+1u].y;
  if((entry.x>>16u)!=${glyph}u||seed==0u||(seed>>31u)!=0u){continue;}
  let slot=(seed-1u)/2u;let side=(seed-1u)&1u;
  if(slot>=size||slot/cols!=row||(spans[slot][side]&65535u)!=${glyph}u){continue;}
  if(currentAxisGoal(seed)!=i32(entry.y)){continue;}
  let tracks=regions[base+2u*j+1u].x;
  spans[size+slot][side+2u]=1u|(select(15u,tracks,tracks!=0u)<<1u);
 }
}
// One producer owns a connected current axis. Share its validated offset,
// preserving slight geometric lean. A newly visible row does not cast a vote.
@compute @workgroup_size(64) fn axes(@builtin(global_invocation_id) gid:vec3u){
 let size=view.extent.z*view.extent.w;
 if(gid.x>=2u*size){return;}
 let first=gid.x+1u;let slot=gid.x/2u;let side=gid.x&1u;
 if((spans[slot][side]&65535u)!=${glyph}u||spans[size+slot][side+2u]==0u){return;}
 let row=slot/view.extent.z;
 if(row>0u&&axisNeighbor(first,row-1u)!=0u){return;}
 var last=row;var tag=first;var votes:array<u32,5>;
 var low=currentAxisGoal(first);var high=low;
 for(var r=row;r<view.extent.w;r++){
  let goal=currentAxisGoal(tag);low=min(low,goal);high=max(high,goal);
  // Local one-pixel steps can also follow a curved outline. Only an axis
  // whose complete current extent stays within one pixel shares a hold.
  if(high-low>1){return;}
  let linked=uprightCorrespondence(tag);
  let evidence=uprightEvidence(r,goal,tag,linked,true);
  if(evidence.z!=0){votes[u32(evidence.x-goal+2)]++;}
  last=r;
  if(r+1u>=view.extent.w){break;}
  let next=axisNeighbor(tag,r+1u);
  if(next==0u){break;}
  tag=next;
 }
 // Keep the established pair behavior. Consensus is needed for longer axes.
 if(last-row<2u){return;}
 var shift=0;var most=0u;
 for(var d=-2;d<=2;d++){
  let n=votes[u32(d+2)];
  if(n>most||(n==most&&(abs(d)<abs(shift)||(abs(d)==abs(shift)&&d<shift)))){shift=d;most=n;}
 }
 tag=first;
 for(var r=row;r<=last;r++){
  let goal=currentAxisGoal(tag);
  let decision=u32(clamp(goal+shift,0,i32(view.extent.x)-1))|65536u;
  spans[size+(tag-1u)/2u][(tag-1u)&1u]=decision;
  if(r<last){tag=axisNeighbor(tag,r+1u);}
 }
}
fn sharedUpright(row:u32,goal:i32,span:u32,correspondence:vec2u,ownOnly:bool)->vec2i{
 let decision=spans[view.extent.z*view.extent.w+(span-1u)/2u][(span-1u)&1u];
 if(!ownOnly&&(decision&65536u)!=0u){
  let x=i32(decision&65535u);
  if(abs(x-goal)<=2){return vec2i(x,1);}
 }
 return uprightEvidence(row,goal,span,correspondence,ownOnly).xy;
}
`;
}
