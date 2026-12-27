// Native tone passages own their shared choice of runs, legal spaces and
// transient backtracking. Current spans supply glyph/count requests; receiver
// ownership stays authoritative. History prices change, never current demand.
// Bit n: native 5px and 11px spaces fill exactly n pixels between two marks.
// 11 = 1 modulo 5, so the fewest wide spaces is n % 5. All from 40 can.
export const spaceGaps = [0, 32].map(first => Array.from({ length: 32 }, (_, i) => first + i)
    .reduce((bits, n) => n >= 5 && n >= 11 * (n % 5) ? bits | 1 << (n - first) : bits, 0) >>> 0);
// WGSL contract: view/font/spans/history/regions and the receiver helpers are
// shared with ink. This producer writes only the space between final strokes.
export const toneLayout = `
// Fill only the writable gap between two final contour marks. Never move
// either endpoint. The final gap on a row has no right-hand constraint.
fn onReceiver(p:vec2i,owner:vec2u,material:u32)->bool{
 if(any(vec2u(p)>=view.extent.xy)){return false;}
 return all(textureLoad(owners,p,0).xy==owner)&&receiverMaterial(traitAt(p))==material&&textureLoad(surface,p,0).w>0;
}
// The two records per tone column are free between contour solve and
// passage backtracking. Each lane builds a column's immutable support
// before the serial gap choice. Bit i means that one whole glyph cannot
// start i pixels after the leftmost possible start of the longest run.
// The widest request (four 8px dashes) needs 16+3*8=40 such positions.
fn supportColumn(row:u32,column:u32){
 let slot=row*view.extent.z+column;
 let part=spans[slot].zw;let limit=(part.x>>8u)&7u;
 if(limit==0u){return;}
 let key=history[currentCell(slot)].xy;
 let index=groupGlyph(part.x)*20u;
 let width=font[index];let occupied=font[index+18u];
 let start=i32(column*16u+groupCentre(part.x))-i32(8u+width*limit/2u);
 let positions=16u+width*(limit-1u);
 var missed=vec2u(0);
 // Check the baseline continuously, including the spaces between ink
 // points. A hole invalidates every glyph straddling it.
 var clear=0u;
 for(var k=0u;k<positions+width-1u;k++){
  let p=vec2i(start+i32(k),i32(row*17u));
  clear=select(0u,clear+1u,onReceiver(p+vec2i(0,12),key,part.y));
  if(k+1u<width){continue;}
  let i=k+1u-width;let origin=p-vec2i(i32(width)-1,0);
  var live=clear>=width;
  for(var lines=occupied;live&&lines!=0u;lines&=lines-1u){
   let y=firstTrailingBit(lines);
   for(var mask=font[index+1u+y];mask!=0u;mask&=mask-1u){
    let pixel=origin+vec2i(i32(firstTrailingBit(mask))-8,i32(y));
    if(!onReceiver(pixel,key,part.y)){live=false;break;}
   }
  }
  if(!live){missed[i>>5u]|=1u<<(i&31u);}
 }
 regions[(row*24u+22u)*view.extent.z+column*2u]=missed;
}
// Choose the runs of one passage together. The cost of a run is what the
// current surface asks for: its distance from the receiver's centre, and
// every requested mark that is missing. History adds only the cost of
// changing the last drawn run. Keeping a legal printed run has no change
// cost; candidate positions no longer depend on which phase was drawn last.
struct Chain {end:u32,cost:u32,last:u32}
struct Finish {column:u32,cost:u32,record:u32}
// Bit i: native spaces can fill a gap of d+i pixels. Tone never touches
// another mark, so the gap is at least one narrow space. All from 40 can.
fn spaces(d:i32)->u32{
 let low=${spaceGaps[0]}u;let high=${spaceGaps[1]}u;
 if(d>=40){return 0xffffffffu;}
 if(d>=32){return (high>>u32(d-32))|~(0xffffffffu>>u32(d-32));}
 if(d<=0){return select(0u,low<<u32(-d),d>-32);}
 return (low>>u32(d))|(high<<u32(32-d));
}
fn passage(left:u32,right:u32,row:u32,terminal:bool)->vec3u{
 if(right<=left+12u){return vec3u(0);}
 let offset=row*view.extent.z;
 let first=(left+7u)/16u;
 let base=(row*24u+22u)*view.extent.z+first*2u;
 let inf=0x0fffffffu;
 // The cheapest open chains, each with its own end. last = the column of its
 // final run plus one, and which of that run's four forms. Zero = no run yet.
 var open:array<Chain,8>;
 for(var s=0u;s<8u;s++){open[s]=Chain(left,select(inf,0u,s==0u),0u);}
 // A path that can close the fixed gap now can always skip the rest.
 // Keep the cheapest such exit separately. Cheaper partial runs that
 // cannot close must not evict it from the continuation beam.
 var finish=Finish(0u,inf,0u);
 var column=first;
 for(;column<view.extent.z&&column*16u+8u<right;column++){
  let slot=offset+column;
  let part=spans[slot].zw;
  let limit=(part.x>>8u)&7u;
  if(limit==0u){continue;}
  let missed=regions[base+(column-first)*2u];
  let glyph=groupGlyph(part.x);let centre=column*16u+groupCentre(part.x);
  let width=font[glyph*20u];
  // First failed native advance bounds all candidate prefixes at this x.
  var stride=1u;
  for(var i=1u;i<limit;i++){stride|=1u<<(i*width);}
  let held=part.x>>16u;
  let priorCount=select(0u,(held>>4u)&15u,(held>>8u)==(glyph&255u));
  let priorX=centre+(held&15u)-8u-width*priorCount/2u;
  let priorEnd=priorX+width*priorCount;
  let skip=44u*limit+40u*priorCount+select(0u,42u,priorCount>0u);
  finish.cost=min(inf,finish.cost+skip);
  // Keep one vector lane per backtrack slot. Slots stay in insertion
  // order, including equal-cost ties and replacement of the first worst.
  var ends=vec4u(0);var costs=vec4u(inf);var records=vec4u(0);
  // Bit i of a mask is column low+i. The cheapest chain that can reach a
  // column with native spaces serves it; a dearer one cannot do better.
  let low=max(left+5u,centre-min(centre,width*limit/2u+8u));
  let high=min(centre+7u-width/2u,right-min(right,width+5u));
  var columns=select(0u,0xffffffffu>>(31u-min(31u,high-low)),high>=low);
  var worst=inf;
  for(var s=0u;s<8u&&columns!=0u;s++){
   let chain=open[s];
   if(chain.cost>=worst&&(terminal||chain.cost>=finish.cost)){break;}
   var reach=columns&spaces(i32(low)-i32(chain.end));
   columns&=~reach;
   for(;reach!=0u;reach&=reach-1u){
    let x=low+firstTrailingBit(reach);
    let moved=u32(abs(i32(x)-i32(priorX)));
    let bit=x+8u+width*limit/2u-centre;
    let failed=(missed.x>>bit)|select(missed.y<<(32u-bit),0u,bit==0u);
    let stop=firstTrailingBit(failed&stride);
    if(stop==0u){continue;}
    for(var count=limit;count>0u;count--){
     let end=x+width*count;let aim=centre-width*count/2u;
     if(width*count>stop||end+5u>right||x+8u<aim||x>aim+7u){continue;}
     let err=i32(x)-i32(aim);let both=min(priorCount,count);
     let covered=min(priorEnd,end)-min(min(priorEnd,end),max(priorX,x));
     let kept=select(0u,covered/width,moved%width==0u);
     let cost=chain.cost+u32(err*err)+44u*(limit-count)+40u*(priorCount-both)+
      select(0u,42u,moved>0u&&both>0u)+min(84u*(both-min(both,kept)),both*min(84u,moved*21u/2u));
     let record=chain.last|(count<<14u)|((x+40u-centre)<<17u);
     if(!terminal&&cost<finish.cost&&nativeGap(right-end)){finish=Finish(column,cost,record);}
     if(cost>=worst){continue;}
     // Keep one chain for each end, and the four cheapest ends.
     let duplicate=ends==vec4u(end);
     if(any(duplicate&(costs<=vec4u(cost)))){continue;}
     let targetSlot=select(costs==vec4u(worst),duplicate,any(duplicate));
     let place=select(select(select(3u,2u,targetSlot.z),1u,targetSlot.y),0u,targetSlot.x);
     let slotMask=vec4u(0,1,2,3)==vec4u(place);
     ends=select(ends,vec4u(end),slotMask);
     costs=select(costs,vec4u(cost),slotMask);
     records=select(records,vec4u(record),slotMask);
     worst=max(max(costs.x,costs.y),max(costs.z,costs.w));
    }
   }
  }
  for(var s=0u;s<8u;s++){open[s].cost=min(inf,open[s].cost+skip);}
  for(var k=0u;k<4u;k++){
   if(costs[k]==inf){continue;}
   let form=Chain(ends[k],costs[k],((column+1u)<<2u)|k);
   regions[base+(column-first)*2u+(k>>1u)][k&1u]=records[k];
   // The chains stay in order of cost.
   var s=8u;
   for(;s>0u&&open[s-1u].cost>form.cost;s--){if(s<8u){open[s]=open[s-1u];}}
   if(s<8u){open[s]=form;}
  }
 }
 // Close the passage with native spaces. Any run is better than bare paper.
 var best=inf;var last=0u;
 for(var s=0u;s<8u;s++){
  if(open[s].last!=0u&&open[s].cost<best&&(terminal||nativeGap(right-open[s].end))){best=open[s].cost;last=open[s].last;}
 }
 // Preserve a complete passage whenever the ordinary solve has one.
 // Recover a saved exit only when the alternative would be bare paper.
 if(last==0u&&finish.cost<inf){
  // Every predecessor belongs to an earlier column, so its records
  // remain intact when we publish the final step for backtracking.
  regions[base+(finish.column-first)*2u].x=finish.record;
  last=(finish.column+1u)<<2u;
 }
 var out=column-first;var groups=0u;var total=0u;
 for(;last!=0u;){
  let c=(last>>2u)-1u;let k=last&3u;
  let rec=regions[base+(c-first)*2u+(k>>1u)][k&1u];
  let count=(rec>>14u)&7u;let tone=spans[offset+c].z;
  let glyph=groupGlyph(tone);let centre=c*16u+groupCentre(tone);
  let x=(rec>>17u)+centre-40u;
  history[linkCell(offset+c,false)].w|=((glyph<<8u)|(count<<4u)|(x+8u+font[glyph*20u]*count/2u-centre))<<16u;
  last=rec&16383u;
  out--;groups++;total+=count;
  regions[base+out*2u]=vec2u(x,(glyph<<4u)|count);
 }
 return vec3u(base+2u*out,groups,total);
}
`;
