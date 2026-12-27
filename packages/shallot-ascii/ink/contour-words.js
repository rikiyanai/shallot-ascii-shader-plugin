import { terminalContact, shortPost } from './terminal-contact.js';
import { compactContacts } from './compact-contacts.js';
import { clearRoundFlag, closedRoundFlag } from '../surface/radial-source.js';
import { curveSupport } from './curve-support.js';
import bank from './native-glyphs.json';
import { rowRadius } from './native-row-layout.js';
const levelGlyph = bank.glyphs.findIndex(g => g.text === '─');
const shortGlyph = bank.glyphs.findIndex(g => g.text === '‐');
// Words carry their actual native advances. No padding, aspect correction,
// scaling or glyph slicing: marks use exactly the same font as text export.
const fragments = [
    '', 'γ', '⌒ヽ', 'ゝ', '__ノ', '___,ノ', 'i', 'ｉ', '_、--', '.,_', ",'", "',", "ﾞ'", "---", "'゛",
    ',.´', '／', '/', 'l', '､', '＼', 'ゝ、', '丶、', 'ヽ', '!', ',.', '-─-', '、', '｀', 'ｰ-', '-‐´',
    '(', ')', '⌒', 'ノ', '_ノ', '‐´', '´', '（', '）', '｛', '｝', '乂', '_乂', '__', '_‐', '‐_', 'ゝ_', '_ノ´',
    '-', '─', '──', '＿', '＿＿', '￣', '￣￣'
];
// The middle slash always sits on the measured crossing, even when
// the two shoulders change length. Each pair is mirrored in native text.
const crossingBase = fragments.length + 1;
fragments.push("'＼_", '｀＼_,', '￣＼＿', "_／'", ',_／´', '＿／￣');
fragments.push('(⌒)');
const stride = 8;
if (fragments.length > 63)
    throw Error('Contour history word ID exceeds six bits');
export const wordOffset = bank.glyphs.length * 20 + 128;
// Compound terminals are settled once, without a temporal word ID.
// Only the six-bit curve vocabulary above can write fragment votes.
const rowWords = [...fragments, shortPost];
if (rowWords.length > 32767)
    throw Error('Row word ID exceeds fifteen bits');
export const wordCapacity = rowWords.length * stride;
export function writeWords(table, indices) {
    rowWords.forEach((word, i) => {
        const offset = wordOffset + i * stride;
        if ([...word].length > stride - 2)
            throw Error('Contour word too long');
        for (const c of word) {
            const id = indices.get(c);
            if (id === undefined)
                throw Error('Missing contour stroke ' + c);
            table[offset + 2 + table[offset + 1]] = id;
            table[offset + 1]++;
            table[offset] += bank.glyphs[id].advance;
        }
    });
}
function w(text) {
    const i = fragments.indexOf(text);
    if (i < 0)
        throw Error('Unknown contour word ' + text);
    return (i + 1) + 'u';
}
export const contourWords = `
${curveSupport}
const crossingBase=${crossingBase}u;
const crownWord=${w('(⌒)')};
fn isCrossingWord(id:u32)->bool{return id>=crossingBase&&id<crownWord;}
const openFlank=${w('(')};
const closeFlank=${w(')')};
const wideFlanks=vec2u(${w('（')},${w('）')});
${compactContacts}
${terminalContact(bank.glyphs.findIndex(g => g.text === '┴') + 'u', rowWords.length + 'u', bank.glyphs.findIndex(g => g.text === '｀') + 'u')}
fn crossingWord(length:u32,rising:bool,held:u32)->u32{
 let base=crossingBase+select(0u,3u,rising);
 let small=select(28u,30u,held==base);
 let large=select(42u,40u,held==base+2u);
 return base+select(select(0u,1u,length>=small),2u,length>=large);
}
@group(0) @binding(8) var<storage,read_write> intervals:array<vec4u>;
@group(0) @binding(9) var<storage,read_write> intervalKeys:array<vec2u>;
fn continuity(a:vec4f,b:vec4f)->bool{
 return b.w>0.0 && dot(a.xyz,b.xyz)>0.69 && abs(a.w-b.w)<0.065*max(a.w,b.w);
}
// A seed starts at a visible discontinuity. Bound the walk in screen pixels,
// independent of the mesh, triangle count and number of scene instances.
fn cutBase(y:u32)->u32{
 return 4u+view.extent.z*view.extent.w+y*((view.extent.x+31u)/32u);
}
// Each bit represents the original adjacent-pixel continuity predicate.
// Return the nearest break, inclusive of the last supported pixel.
fn horizontalExtent(p:vec2i,right:bool,limit:i32)->i32{
 let x=u32(p.x);
 let base=cutBase(u32(p.y));
 if(right){
  let end=min(x+u32(limit),view.extent.x-1u);
  var mask=0xffffffffu<<(x%32u);
  for(var k=x/32u;k*32u<end;k++){
   let cuts=atomicLoad(&command[base+k])&mask;
   if(cuts!=0u){return i32(min(end,k*32u+firstTrailingBit(cuts))-x);}
   mask=0xffffffffu;
  }
  return i32(end-x);
 }
 let end=x-min(u32(limit),x);
 if(x==0u){return 0;}
 var mask=0xffffffffu>>(31u-((x-1u)%32u));
 for(var k=i32((x-1u)/32u);k>=i32(end/32u);k--){
  let cuts=atomicLoad(&command[base+u32(k)])&mask;
  if(cuts!=0u){return i32(x-max(end,u32(k)*32u+firstLeadingBit(cuts)+1u));}
  mask=0xffffffffu;
 }
 return i32(x-end);
}
// The clear strip between two words can be narrower than a text cell, and both
// words reserve every cell that touches it. Carry a level contour across when
// its own current samples span the whole strip at the height of a dash.
fn levelAcross(row:u32,start:u32,end:u32)->bool{
 let first=(start+1u)/2u;let stop=end/2u;
 if(first>=stop){return false;}
 // Intersect one fixed height. Following a drifting path flattens slants.
 var held=0x3cu;
 for(var b=first;b<stop;b++){
  let edge=history[(4u+u32(view.history.y))*view.extent.z*view.extent.w+row*view.extent.z+b/8u].zw;
  held&=rowsOf(edge&vec2u(0x01010101u<<(b%8u)));
  if(held==0u){return false;}
 }
 return true;
}
fn dashBetween(pen:u32,row:u32,start:u32,end:u32)->u32{
 if(start==0u||start>=end||end-start>24u||pen+${bank.glyphs[shortGlyph].advance}u>end+${rowRadius}u){return 0u;}
 if(!levelAcross(row,start,end)){return 0u;}
 return ${shortGlyph}u|(((start+end)/2u-${bank.glyphs[shortGlyph].advance / 2}u)<<16u);
}
// Admit a current horizontal stroke before a curve in the same cell.
// Whole-cell curve reservation must not erase another visible owner's line.
// Existing row windows share clearance; no prior position is consulted.
fn strokeBeforeCurve(pen:u32,row:u32,entry:u32,base:u32,leftX:u32,key:vec2u)->u32{
 if((entry&65535u)!=${levelGlyph}u){return pen;}
 let aim=u32(max(0,i32(base)+(bitcast<i32>(entry)>>16u)));
 if(aim>=leftX){return pen;}
 var glyph=entry;
 if(max(pen,aim)+font[(entry&65535u)*20u]>leftX){
  glyph=(entry&0xffff0000u)|${shortGlyph}u;
 }
 let width=font[(glyph&65535u)*20u];
 if(max(pen,aim)+width>leftX+${2 * rowRadius}u||aim+width>leftX+${rowRadius}u){return pen;}
 let baseline=select(${bank.glyphs[levelGlyph].points[0][1]},${bank.glyphs[shortGlyph].points[0][1]},(glyph&65535u)==${shortGlyph}u);
 var drawX=pen;
 if(drawX<aim){let gap=aim-drawX;drawX+=(gap/11u)*11u+((gap%11u+2u)/5u)*5u;}
 if(drawX>=leftX){return pen;}
 let reach=min(width,leftX-drawX);
 let needed=width-min(width,2u);
 if(reach<needed||!levelAcross(row,drawX,drawX+reach)){return pen;}
 // Keep the native baseline; locate its current stroke within two pixels.
 for(var probe=0;probe<5;probe++){
  let dy=select((probe+1)/2,-((probe+1)/2),(probe&1)!=0);
  let start=vec2i(i32(drawX),i32(row)*17+baseline+dy);
  if(start.y<2||start.x<0||start.y+2>=i32(view.extent.y)||start.x+i32(reach)>i32(view.extent.x)){continue;}
  let owner=textureLoad(owners,start,0).xy;
  if(all(owner==vec2u(0))||all(owner==key)){continue;}
  var edges=0u;var valid=true;
  for(var j=0u;j<reach;j++){
   let p=start+vec2i(i32(j),0);let sample=at(p);
   if(any(textureLoad(owners,p,0).xy!=owner)||sample.w<=0){valid=false;break;}
   let up=p-vec2i(0,2);let down=p+vec2i(0,2);
   if(any(textureLoad(owners,up,0).xy!=owner)||any(textureLoad(owners,down,0).xy!=owner)||edgeSide(sample,at(up),at(down))!=0){edges++;}
  }
  if(valid&&edges>=needed){return place(pen,row,glyph,base);}
 }
 return pen;
}
fn extentFrom(p:vec2i,step:vec2i,key:vec2u,limit:i32)->i32{
 if(step.x!=0&&all(p>=vec2i(0))&&all(p<vec2i(view.extent.xy))&&all(textureLoad(owners,p,0).xy==key)){
  return horizontalExtent(p,step.x>0,limit);
 }
 // Load a block before testing it. Adjacent pairs retain exact one-pixel
 // continuity, including narrow holes and the first ownership change.
 let reach=select(p,vec2i(view.extent.xy)-1-p,step>vec2i(0));
 let stop=min(limit,dot(abs(step),reach));
 var a=at(p);
 for(var base=0;base<stop;base+=8){
  let origin=p+step*base;
  var breaks=0u;
  ${Array.from({ length: 8 }, (_, i) => `let q${i}=origin+step*${i + 1};
  let v${i}=at(q${i});
  let ok${i}=all(textureLoad(owners,q${i},0).xy==key);`).join('\n  ')}
  ${Array.from({ length: 8 }, (_, i) => `breaks|=select(${1 << i}u,0u,ok${i}&&continuity(${i ? 'v' + (i - 1) : 'a'},v${i}));`).join('\n  ')}
  if(breaks!=0u){return min(stop,base+i32(firstTrailingBit(breaks)));}
  a=v7;
 }
 return stop;
}
fn wordStart(k:u32)->u32{return ${wordOffset - stride}u+k*${stride}u;}
fn wordWidth(k:u32)->u32{return font[wordStart(k)];}
fn piece(k:u32,x:i32)->u32{return k|(u32(max(0,x))<<16u);}
// When another visible stroke takes the start of a turn, preserve its
// exposed end with a narrower spelling. Never advance past the next run.
fn clippedEnd(entry:u32,space:u32)->u32{
 let k=entry&65535u;
 if(wordWidth(k)<=space){return k;}
 if(k==${w('⌒ヽ')}){return select(${w('ヽ')},${w('⌒')},space>=wordWidth(${w('⌒')}));}
 if(k==${w('___,ノ')}||k==${w('__ノ')}){
  if(space>=wordWidth(${w('__ノ')})){return ${w('__ノ')};}
  return select(${w('ノ')},${w('_ノ')},space>=wordWidth(${w('_ノ')}));
 }
 if(k==${w('_ノ´')}){return select(${w('ノ')},${w('_ノ')},space>=wordWidth(${w('_ノ')}));}
 if(k==${w('-‐´')}){return select(${w('´')},${w('‐´')},space>=wordWidth(${w('‐´')}));}
 return k;
}
fn flank(dx:i32,right:bool,upper:bool)->u32{
 // Signed travel in pixels down one row. An inward edge has positive travel.
 if(dx< -23){return select(${w(',.´')},${w('丶、')},right);}
 if(dx< -10){return select(${w('／')},${w('＼')},right);}
 if(dx< -4){return select(${w('/')},${w('ヽ')},right);}
 if(dx< -1){return select(${w(",'")},${w("',")},right);}
 if(dx<=1){return select(select(${w('l')},${w('!')},right),select(${w('i')},${w('ｉ')},right),upper);}
 if(dx<=4){return select(${w("',")},${w(",'")},right);}
 if(dx<=10){return select(${w('､')},${w('/')},right);}
 if(dx<=23){return select(${w('＼')},${w('／')},right);}
 return select(${w('ゝ、')},${w(',.´')},right);
}
// The measurement pass publishes immutable visible chords. Packing the
// width and vertical extents keeps the extra storage at 8 bytes per seed.
@group(0) @binding(12) var<storage,read_write> regions:array<vec2u>;
// Only meshes with a closed circular rim may bridge gaps in their interior.
// Both endpoints must belong to this visible instance. Keep searches local
// so a disconnected part cannot extend the shape across the viewport.
const flatDisc=0x80000000u;
const hollowWord=0xffffu;
const rimLimit=160;
// Scan the source's visible pixels, including the opposite side of a hollow
// rim. Interior holes are uninformative. No endpoint is inferred from depth.
fn rimExtent(p:vec2i,step:vec2i,key:vec2u)->i32{
 let reach=select(p,vec2i(view.extent.xy)-1-p,step>vec2i(0));
 let stop=min(rimLimit,dot(abs(step),reach));
 var last=0;
 for(var i=1;i<=stop;i++){
  if(all(textureLoad(owners,p+step*i,0).xy==key)){last=i;}
 }
 return last;
}
fn rimSlice(p:vec2i,key:vec2u)->vec2u{
 let ex=vec2i(1,0);
 if(rimExtent(p,-ex,key)>1){return vec2u(0);}
 let width=1+rimExtent(p,ex,key);
 if(width<5||width>rimLimit){return vec2u(0);}
 return vec2u(u32(width)|flatDisc,0);
}
// All slices of a rim use the same current-frame observations. Measure the
// widest visible chord and vertical support across the spokes, even when a
// foreground stroke hides the hub. Only the measurement pass writes regions.
fn rimBounds(p:vec2i,key:vec2u,pitch:u32)->vec4i{
 var lo=p;var hi=p;var samples=0;
 let start=u32(max(0,p.x-rimLimit)/2);
 let stop=u32(min(i32(pitch)-1,(p.x+rimLimit)/2));
 // A cell holds eight sample columns of three scanlines, one bit each. Trim
 // the two outer cells to the same window as a scan of every column.
 let head=0xffffffu<<(3u*(start%8u));
 let tail=(1u<<(3u*(stop%8u)+3u))-1u;
 for(var row=max(0,p.y-rimLimit)/17;row<=min(i32(view.extent.w)-1,(p.y+rimLimit)/17);row++){
  let line=u32(row)*(pitch/8u);
  for(var tile=start/8u;tile<=stop/8u;tile++){
   var occupied=atomicLoad(&command[4u+line+tile])&0xffffffu;
   if(tile==start/8u){occupied&=head;}
   if(tile==stop/8u){occupied&=tail;}
   while(occupied!=0u){
    let j=firstTrailingBit(occupied);occupied&=occupied-1u;
    let n=(line+tile)*24u+j;
    let w=regions[n].x;
    if((w&flatDisc)==0u||any(intervalKeys[n]!=key)){continue;}
    let q=vec2i(i32(tile*8u+j/3u)*2,row*17+2+i32(j%3u)*6);
    lo=min(lo,q);hi=max(hi,q+vec2i(i32(w&65535u)-1,0));
    samples++;
   }
  }
 }
 let width=hi.x-lo.x+1;let height=hi.y-lo.y+1;
 if(samples<3||width<14||width>rimLimit||height>rimLimit||2*width>5*height||2*height>5*width){return vec4i(0);}
 // Recover the remaining fraction of a sampling interval at the poles.
 // Look only between the supported sides and stop at the next scanline.
 let middle=(lo.x+hi.x)/2;let first=lo.y;let last=hi.y;
 for(var k=-2;k<=2;k++){
  let x=middle+k*width/10;
  for(var j=1;j<=6;j++){
   let top=first-j;
   if(top>=0&&all(textureLoad(owners,vec2i(x,top),0).xy==key)){lo.y=min(lo.y,top);}
   let bottom=last+j;
   if(bottom<i32(view.extent.y)&&all(textureLoad(owners,vec2i(x,bottom),0).xy==key)){hi.y=max(hi.y,bottom);}
  }
 }
 return vec4i(lo,hi);
}
// Smallest closed tier. A form qualifies only as one complete visible owner,
// so parts of statues, boxes, limbs and occluded crescents keep raw strokes.
fn formPixel(q:vec2i,key:vec2u)->bool{
 if(any(q<vec2i(0))||any(q>=vec2i(view.extent.xy))){return false;}
 return all(textureLoad(owners,q,0).xy==key)&&textureLoad(surface,q,0).w>0.0;
}
// Pixels of this owner above and below q, up to 15 each. A complete round form
// has one unbroken column, so four halving steps replace a pixel walk.
fn smallReach(q:vec2i,key:vec2u)->vec2i{
 var up=0;var down=0;
 for(var s=8;s>0;s/=2){
  if(formPixel(q-vec2i(0,up+s),key)){up+=s;}
  if(formPixel(q+vec2i(0,down+s),key)){down+=s;}
 }
 return vec2i(up,down);
}
// Returns (1, top | bottom<<16) for a proven sphere, otherwise zero. The tests
// run from cheapest and most selective to the final perimeter probe.
fn smallSphere(p:vec2i,chord:i32,key:vec2u,first:vec3f)->vec2u{
 let none=vec2u(0);
 // Flat faces and slivers have one normal along the whole chord.
 if(dot(first,at(p+vec2i(chord-1,0)).xyz)>0.985){return none;}
 let seed=p+vec2i(chord/2,0);
 // Both probes can only hit a column of at least 13 pixels.
 if(formPixel(seed-vec2i(0,6),key)&&formPixel(seed+vec2i(0,6),key)){return none;}
 let reach=smallReach(seed,key);
 let top=seed.y-reach.x;let bottom=seed.y+reach.y;
 let h=bottom-top+1;
 if(h<6||h>12||top<1||bottom+1>=i32(view.extent.y)){return none;}
 // A scanline may only graze the form. Measure its width at the middle row.
 let y=(top+bottom)/2;
 let middle=vec2i(seed.x,y);
 let lo=seed.x-horizontalExtent(middle,false,13);
 let hi=seed.x+horizontalExtent(middle,true,13);
 let w=hi-lo+1;
 if(w<6||w>12||5*abs(w-h)>max(w,h)||lo<1||hi+1>=i32(view.extent.x)){return none;}
 // Compare the normal turn with the turn a sphere of this size must show.
 let x=(lo+hi)/2;
 let sx=max(1,w/5);let sy=max(1,h/5);
 let c=at(vec2i(x,y));let m=c.xyz;
 let l=at(vec2i(lo+sx,y)).xyz;let r=at(vec2i(hi-sx,y)).xyz;
 let t=at(vec2i(x,top+sy)).xyz;let b=at(vec2i(x,bottom-sy)).xyz;
 let spanX=2.0*f32(w-1-2*sx)/f32(w);
 let spanY=2.0*f32(h-1-2*sy)/f32(h);
 let dx=r-l;let dy=b-t;
 let turnX=length(dx);let turnY=length(dy);
 // On a box or corner the middle repeats the normal of one of its sides.
 // The last term needs a convex turn in two independent directions.
 if(dot(m,m)<0.5||abs(turnX-spanX)>0.3*spanX||abs(turnY-spanY)>0.3*spanY||
    min(distance(m,l),distance(m,r))<0.2*spanX||
    min(distance(m,t),distance(m,b))<0.2*spanY||
    dot(cross(dy,dx),m)<0.7*turnX*turnY){return none;}
 // Anything touching the form and nearer than its nearest point occludes it.
 let nearest=max(max(at(vec2i(lo-1,y)).w,at(vec2i(hi+1,y)).w),
                 max(at(vec2i(x,top-1)).w,at(vec2i(x,bottom+1)).w));
 if(nearest>c.w*1.001){return none;}
 // The owner must end on all four axes.
 if(formPixel(vec2i(lo-1,y),key)||formPixel(vec2i(hi+1,y),key)||
    formPixel(vec2i(x,top-1),key)||formPixel(vec2i(x,bottom+1),key)){return none;}
 // Round silhouette: empty box corners, filled diagonals.
 let qx=w/4;let qy=h/4;
 if(formPixel(vec2i(lo,top),key)||formPixel(vec2i(hi,top),key)||
    formPixel(vec2i(lo,bottom),key)||formPixel(vec2i(hi,bottom),key)){return none;}
 if(!formPixel(vec2i(lo+qx,top+qy),key)||!formPixel(vec2i(hi-qx,top+qy),key)||
    !formPixel(vec2i(lo+qx,bottom-qy),key)||!formPixel(vec2i(hi-qx,bottom-qy),key)){return none;}
 // Last, the owner may not continue around the bounding box. Only forms that
 // already look like a sphere get here. Even a one-pixel attachment matters.
 let steps=max(w,h)+1;
 for(var i=0;i<=steps;i++){
  let px=min(lo-1+i,hi+1);let py=min(top-1+i,bottom+1);
  if(formPixel(vec2i(px,top-1),key)||formPixel(vec2i(px,bottom+1),key)||
     formPixel(vec2i(lo-1,py),key)||formPixel(vec2i(hi+1,py),key)){return none;}
 }
 return vec2u(1u,u32(top)|(u32(bottom)<<16u));
}
// Publish occupancy together with the measured slice. The next dispatch
// reads a complete, immutable index for both open and solid contours.
fn publishSlice(index:u32,key:vec2u,slice:vec2u){
 intervalKeys[index]=key;
 regions[index]=slice;
 atomicOr(&command[4u+index/24u],1u<<(index%24u));
}
// The three scanlines share one output band. Each candidate remains a
// screen-space interval, including when the surface is clipped or occluded.
// Two outer normals and one between them, turning the same way throughout.
// Pixels a fifth in and in the middle decide first. On a faceted ball two of
// them can share a facet, so nearby pixels may answer instead. That is tries 2
// and it needs roundMiddle and wholeRound as well. Zero tries is no turn.
struct Turn {a:vec3f,m:vec3f,b:vec3f,tries:i32}
fn turnAlong(p:vec2i,step:vec2i,length:i32,apart:f32)->Turn{
 var turn=Turn(vec3f(0),vec3f(0),vec3f(0),0);
 var limit=apart;
 for(var i=5;i<=10;i+=5){
  turn.a=at(p+step*(length/i)).xyz;
  turn.b=at(p+step*(length-1-length/i)).xyz;
  if(dot(turn.a,turn.b)<=0.96){
   for(var j=0;j<3;j++){
    turn.m=at(p+step*(length/2+select(j,-1,j==2)*(length/8))).xyz;
    if(dot(turn.a,turn.m)<=limit&&dot(turn.m,turn.b)<=limit&&dot(turn.m-turn.a,turn.b-turn.m)>0.0){
     turn.tries=select(2,1,i==5&&j==0);
     return turn;
    }
    limit=0.999;
   }
  }
  limit=0.999;
 }
 return turn;
}
// A bevelled plate has one flat facet across its middle third.
fn roundMiddle(p:vec2i,step:vec2i,length:i32)->bool{
 return dot(at(p+step*(length/3)).xyz,at(p+step*(length-1-length/3)).xyz)<=0.999;
}
// Only a small whole form may use the nearby pixels: a ring two pixels outside
// it holds nothing of this surface, so no part of a statue or a wall qualifies.
// A turned plate leaves its diagonals empty and a ball fills them. A diagonal
// behind something nearer says nothing.
fn wholeRound(seed:vec2i,key:vec2u)->bool{
 let row=vec2i(seed.x-horizontalExtent(seed,false,25),seed.x+horizontalExtent(seed,true,25));
 let x=(row.x+row.y)/2;
 let reach=smallReach(vec2i(x,seed.y),key);
 let lo=vec2i(row.x,seed.y-reach.x);let hi=vec2i(row.y,seed.y+reach.y);
 let size=hi-lo+1;
 if(max(size.x,size.y)>24){return false;}
 let inset=size/5;
 let near=at((lo+hi)/2).w*1.001;
 for(var k=0;k<4;k++){
  let q=select(lo+inset,hi-inset,vec2<bool>((k&1)!=0,(k&2)!=0));
  if(!formPixel(q,key)&&at(q).w<=near){return false;}
 }
 for(var i=0;i<=max(size.x,size.y)+3;i++){
  let q=min(lo-2+i,hi+2);
  if(formPixel(vec2i(q.x,lo.y-2),key)||formPixel(vec2i(q.x,hi.y+2),key)||
     formPixel(vec2i(lo.x-2,q.y),key)||formPixel(vec2i(hi.x+2,q.y),key)){return false;}
 }
 return true;
}
@compute @workgroup_size(64) fn measure(@builtin(global_invocation_id) tid:vec3u){
 let pitch=view.extent.z*8u;
 if(tid.x>=pitch){return;}
 let row=tid.y/3u;let sampleY=tid.y%3u;
 let index=(row*pitch+tid.x)*3u+sampleY;
 regions[index]=vec2u(0);
 let p=vec2i(i32(tid.x)*2,i32(row)*17+2+i32(sampleY)*6);
 if(any(p>=vec2i(view.extent.xy))){return;}
 let a=at(p);
 if(a.w<=0.0){return;}
 let key=textureLoad(owners,p,0).xy;
 let ex=vec2i(1,0);let ey=vec2i(0,1);
 let prev=p-ex*2;
 if(p.x>=2&&continuity(a,at(prev))&&all(textureLoad(owners,prev,0).xy==key)){return;}
 let sampleTraits=traitAt(p);
 // A directional mesh supplies its own open and closed contour evidence.
 if((sampleTraits&4u)!=0u){return;}
 if((sampleTraits&boxMask)==boxShell){
  if(sampleY==0u&&view.light.w==0.0&&p.x>=2&&faceAt(prev,key)&&abs(dot(a.xyz,at(prev).xyz))<0.01){
   regions[index].y=1u;intervalKeys[index]=key;
  }
 }else if((sampleTraits&8u)!=0u){
  let rim=rimSlice(p,key);
  if(rim.x!=0u){publishSlice(index,key,rim);return;}
 }
 let width=1+extentFrom(p,ex,key,224);
 if(width>1&&width<=12&&p.x+width<i32(view.extent.x)&&!formPixel(p+ex*width,key)){
  let small=smallSphere(p,width,key,a.xyz);
  if(small.x!=0u){
   publishSlice(index,key,vec2u(u32(width),small.y));
   return;
  }
 }
 if(width<8||width>224){return;}
 let mid=p+ex*(width/2);
 let across=turnAlong(p,ex,width,0.999);
 if(across.tries==0||(across.tries>1&&!roundMiddle(p,ex,width))){return;}
 let up=extentFrom(mid,-ey,key,204);
 let down=extentFrom(mid,ey,key,204);
 let height=up+down+1;
 if(height<10){return;}
 // A single bending chord can be a cylinder, a fold or a partial limb.
 // Require the normal field to turn in two independent directions before
 // a closed word takes ownership of this span. The vertical chord already
 // ends at the first hole, depth break or change of surface. Use the same
 // down-cross-right orientation as the geometry pass, rejecting saddles.
 let axis=mid-ey*up;
 let downward=turnAlong(axis,ey,height,1.1);
 if(downward.tries==0){return;}
 if(across.tries+downward.tries>2&&(!roundMiddle(p,ex,width)||!roundMiddle(axis,ey,height)||
    !wholeRound(vec2i(mid.x,p.y+(down-up)/2),key))){return;}
 let dx=across.b-across.a;let dy=downward.b-downward.a;
 let bend=dot(cross(dy,dx),downward.m);
 if(bend<=0.0||bend*bend<0.25*dot(dx,dx)*dot(dy,dy)){return;}
 publishSlice(index,key,vec2u(u32(width),u32(p.y-up)|(u32(p.y+down)<<16u)));
}
fn curveCell(slot:u32,previous:bool)->u32{
 let phase=u32(view.history.y);
 return (10u+select(phase,1u-phase,previous))*view.extent.z*view.extent.w+slot;
}
// Only emitted bands write history. A one-row shape can straddle the
// baseline boundary, so query the other side within the two-pixel deadband.
// The prior must also contain this projected x, not merely share its tile.
fn curveBandAt(xy:vec2f,key:vec2u)->vec3i{
 let cell=vec2i(xy)/vec2i(16,17);
 let local=xy.y-f32(cell.y*17);
 let side=select(-1,1,local>=8.5);
 for(var j=0;j<2;j++){
  if(j!=0&&local>=2.0&&local<15.0){break;}
  let row=cell.y+j*side;
  if(row<0||row>=i32(view.extent.w)){continue;}
  let prior=history[curveCell(u32(row)*view.extent.z+u32(cell.x),true)];
  let count=i32(prior.z&7u);let first=i32(prior.z>>16u);
  if(count==0||any(prior.xy!=key)){continue;}
  let end=prior.w>>16u;let width=prior.w&65535u;
  if(xy.x>=f32(end)||xy.x<f32(i32(end)-i32(width)-1)){continue;}
  if(j!=0&&(count!=1||first!=row)){continue;}
  return vec3i(count,first,i32(width));
 }
 return vec3i(0);
}
// Track the elected chord, independent of the tone receiver and its material.
// Reproject only a real visible point. The prior supplies no geometry.
fn previousCurve(p:vec2i,key:vec2u)->vec3i{
 if(view.history.x==0||view.history.w==0||any(p<vec2i(0))||any(p>=vec2i(view.extent.xy))||
    any(textureLoad(owners,p,0).xy!=key)){return vec3i(0);}
 let uv=(vec2f(p)+0.5)/vec2f(view.extent.xy);
 let z=depthAt(p);
 // The previous picture is only known for the base camera.
 if(z>1){return vec3i(0);}
 let old=view.previousClip*(view.inverseClip*vec4f(uv*vec2f(2,-2)+vec2f(-1,1),z,1));
 if(old.w<=0||old.z<0||old.z>old.w){return vec3i(0);}
 let xy=pixelOf(old);
 if(any(xy<vec2f(0))||any(xy>=vec2f(view.extent.xy))||
    any(abs(xy-vec2f(p)-0.5)>vec2f(16,17))){return vec3i(0);}
 return curveBandAt(xy,key);
}
// Nine native positions are tested on the current frame. A short level
// uses the existing six ink pixels within the two-pixel native registration range.
fn shaftEnds(side:i32,other:i32,step:i32,base:i32,targetX:i32,key:vec2u)->u32{
 var allowed=0u;
 for(var y=base+2;y>=base-2;y--){
  let contact=rimContact(side,other,step,y,base,targetX-4,${bank.glyphs[shortGlyph].points.length},key);
  if(contact.clearance>0.&&any(contact.owner!=key)){allowed|=contact.starts;}
 }
 return allowed;
}
fn pairedRim(lo:i32,hi:i32,bottom:i32,row:u32,key:vec2u,crown:bool)->u32{
 let y=i32(row)*17+${bank.glyphs[shortGlyph].points[0][1]};
 // One short line, a full lower return, and two narrow flanks use
 // 8+16+5+5 columns, leaving room for one to four native spaces.
 if(bottom<y+4||hi-lo<39||hi-lo>54){return 0u;}
 let floor=(lo+hi-16)/2;
 if(crown){return shaftEnds(lo,hi+1,1,y,floor-2,key)<<6u;}
 let l=rimEndpoints(shaftEnds(lo,hi+1,1,y,floor-2,key),floor+2,bottom,16,key);
 let r=rimEndpoints(shaftEnds(hi-1,lo-2,-1,y,floor+9,key),floor-11,bottom,16,key);
 let flipped=countOneBits(r)>countOneBits(l);
 let mask=select(l,r,flipped);
 if(mask==0u){return 0u;}
 // Bits 6..15 are transient interval data, never part of a word ID.
 return (mask<<6u)|select(0u,0x8000u,flipped);
}
// Both alternatives own the same current rim. Its normal spelling establishes
// the legal outer interval. A second spelling is legal only if its two native
// turns, full lower return and foreground member fit between the same neighbors.
fn placePair(base:u32,pen:u32,next:u32,lo:u32,hi:u32,mask:u32,crown:bool)->u32{
 let right=(mask&512u)!=0u;
 let centre=(lo+hi-16u)/2u-select(2u,7u,right);
 let leastLeft=select(5u,8u,crown);
 let content=select(24u,8u,crown);
 let leastRight=select(5u,wordWidth(${w('⌒ヽ')}),crown);
 let minimum=content+leastRight;
 var start=0u;var middle=0u;var end=0u;var left=0u;var tailID=0u;var best=0xffffffffu;
 for(var choices=mask&511u;choices!=0u;choices&=choices-1u){
  let bit=firstTrailingBit(choices);
  let x=centre+bit-4u;
  if(x<pen+leastLeft||x+minimum>next||x+minimum>hi+4u){continue;}
  var first=0u;var a=5u;var turn=0u;
  for(var u=max(pen,lo-min(4u,lo));u<=min(x-leastLeft,lo+4u);u++){
   if(!nativeGap(u-pen)){continue;}
   let distance=u32(abs(i32(lo)-i32(u)));
   if(distance>=a){continue;}
   let room=x-u;
   if(crown){
    if(!nativeGap(room-8u)){continue;}
    turn=${w('/')};
   }else if(nativeGap(room-5u)){turn=${w('(')};}
   else if(room>=8u&&nativeGap(room-8u)){turn=${w('（')};}
   else if(room>=12u&&nativeGap(room-12u)){turn=${w('ゝ')};}
   else{continue;}
   first=u;a=distance;
  }
  if(turn==0u){continue;}
  var last=0u;var b=5u;var tail=0u;
  for(var end=max(x+minimum,hi-4u);end<=min(next,hi+4u);end++){
   if(next!=view.extent.x&&!nativeGap(next-end)){continue;}
   let distance=u32(abs(i32(hi)-i32(end)));
   if(distance>=b){continue;}
   let room=end-x-content;
   if(crown){
    if(!nativeGap(room-leastRight)){continue;}
    tail=${w('⌒ヽ')};last=end-leastRight;
   }else if(room>=11u&&nativeGap(room-11u)){tail=${w('ノ')};last=end-11u;}
   else if(room>=8u&&nativeGap(room-8u)){tail=${w('）')};last=end-8u;}
   else if(nativeGap(room-5u)){tail=${w(')')};last=end-5u;}
   else{continue;}
   b=distance;
  }
  if(b>4u){continue;}
  let error=a+b+u32(abs(i32(bit)-4));
  if(error<best){best=error;start=first;middle=x;end=last;left=turn;tailID=tail;}
 }
 if(left==0u){return 0u;}
 let dash=${shortGlyph}u;let low=0x8000u|${w('＿')};
 var glyphs=vec4u(0x8000u|left,select(dash,low,right),select(low,dash,right),0x8000u|tailID);
 var positions=vec4u(start,middle,middle+select(8u,16u,right),end);
 if(crown){glyphs.z=glyphs.w;positions.z=end;}
 for(var k=0u;k<select(4u,3u,crown);k++){regions[base+k]=vec2u((glyphs[k]<<16u)|positions[k],0u);}
 return left;
}
fn isCrownTurn(record:u32)->bool{return ((record>>16u)&63u)==${w('/')};}
// Follow one owner sideways from a thin run, allowing a two-pixel slope per
// step. Only something nearer, such as a crank pin, may interrupt it briefly.
// Returns the visible ends, and 1 when the part crosses in front of the rim.
fn traceBar(q:vec2i,bar:vec2u,key:vec2u,lo:i32,hi:i32,probe:i32)->vec3i{
 let size=vec2i(view.extent.xy);
 var ends=vec2i(q.x);var over=0;var under=0;
 for(var side=0;side<2;side++){
  let step=select(-2,2,side==1);
  var y=q.y;var z=textureLoad(depthField,q,0);var gap=0;
  for(var x=q.x+select(0,2,side==1);x>=max(0,lo-2)&&x<=min(size.x-1,hi+1);x+=step){
   var found=false;
   for(var j=0;j<5;j++){
    let v=y+select((j+1)/2,-((j+1)/2),(j&1)!=0);
    if(v<0||v>=size.y){continue;}
    if(all(textureLoad(owners,vec2i(x,v),0).xy==bar)){y=v;found=true;break;}
   }
   if(!found){
    gap++;
    if(gap>2||textureLoad(depthField,vec2i(x,y),0)<=z){break;}
    continue;
   }
   gap=0;z=textureLoad(depthField,vec2i(x,y),0);
   if(side==0){ends.x=x;}else{ends.y=x;}
   // Compare with the rim or a spoke directly beside the part. Nearby pixels
   // avoid guessing the depth of a tilted wheel.
   for(var k=-1;k<=1;k+=2){
    let e=vec2i(x,y+k*probe);
    if(e.y<0||e.y>=size.y||any(textureLoad(owners,e,0).xy!=key)){continue;}
    if(textureLoad(depthField,e,0)<z){over++;}else{under++;}
   }
  }
 }
 // A rod may end at its pin inside the wheel, but must pass over one side.
 let crosses=ends.x<=lo+2||ends.y>=hi-3;
 let length=min(ends.y,hi-1)-max(ends.x,lo)+1;
 let accepted=crosses&&over>=2&&over>=3*under&&length>=max(8,(hi-lo)*3/8);
 return vec3i(ends,select(0,1,accepted));
}
// True when something nearer passes across the rim beside this side. Rim
// pixels must show above and below it in one column, both farther away.
fn rimCrossed(side:i32,step:i32,reach:i32,y0:i32,y1:i32,thin:i32,key:vec2u)->bool{
 for(var k=1;k<=reach;k+=2){
  let x=side+step*k;
  var last=-1;var behind=0.0;var front=0.0;
  for(var y=max(0,y0-thin);y<=min(i32(view.extent.y)-1,y1+thin);y++){
   let z=textureLoad(depthField,vec2i(x,y),0);
   if(any(textureLoad(owners,vec2i(x,y),0).xy!=key)){front=max(front,z);continue;}
   let middle=(last+y)/2;
   if(last>=0&&y-last>3&&y-last<=thin+4&&front>max(behind,z)&&middle>=y0&&middle<=y1){return true;}
   last=y;behind=z;front=0.0;
  }
 }
 return false;
}
// Longest supported crossing whose middle lies in this band of the rim.
// Returns left, right, middle y and 1. Three columns avoid a hub or a boss.
fn crossbar(lo:i32,hi:i32,y0:i32,y1:i32,thin:i32,key:vec2u)->vec4i{
 var best=vec4i(0);var longest=0;
 for(var s=0;s<3;s++){
  let x=lo+(hi-lo)*select(select(5,3,s==1),4,s==0)/8;
  var y=y0;
  while(y<=y1){
   let bar=textureLoad(owners,vec2i(x,y),0).xy;
   if(all(bar==key)||textureLoad(depthField,vec2i(x,y),0)<=0.0){y++;continue;}
   var top=y;var bottom=y;
   while(top>0&&bottom-top<thin&&all(textureLoad(owners,vec2i(x,top-1),0).xy==bar)){top--;}
   while(bottom+1<i32(view.extent.y)&&bottom-top<thin&&all(textureLoad(owners,vec2i(x,bottom+1),0).xy==bar)){bottom++;}
   y=bottom+1;
   let middle=(top+bottom)/2;
   if(bottom-top>=thin||middle<y0||middle>y1){continue;}
   let found=traceBar(vec2i(x,middle),bar,key,lo,hi,(bottom-top)/2+2);
   if(found.z==0){continue;}
   let length=min(found.y,hi-1)-max(found.x,lo)+1;
   if(length>longest){longest=length;best=vec4i(found.xy,middle,1);}
  }
  // Sampling every other pixel can stop one short of either side.
  if(longest>=hi-lo-3){break;}
 }
 return best;
}
// A visible chord can end on the frame or at an occluder. Neither is a
// turning point on the object. Keep the raw boundary where the chord is
// cut. Only a step from this surface into open space supports a closed end.
fn exposedEnd(p:vec2i,step:vec2i,key:vec2u)->bool{
 let q=p+step;
 if(any(q<vec2i(0))||any(q>=vec2i(view.extent.xy))){return false;}
 if(any(textureLoad(owners,p,0).xy!=key)){return false;}
 let edge=depthAt(p);
 return edge>0.0&&depthAt(q)<edge;
}
// A one-row word consists of two flanks, not a top and bottom cap.
// A foreground cut may leave both tangents and the far end in view.
// Require those three visible edges on this owner. A crop, a strip
// between occluders or a hidden flank still uses the measured boundary.
fn visibleTurn(north:vec2i,south:vec2i,sides:vec2i,key:vec2u,top:bool,single:bool)->bool{
 let ey=vec2i(0,1);
 if(!single){return exposedEnd(select(south,north,top),select(ey,-ey,top),key);}
 let start=exposedEnd(north,-ey,key);
 let end=exposedEnd(south,ey,key);
 if(start==end){return start;}
 let cut=select(north,south,start);
 let beyond=cut+select(-ey,ey,start);
 if(beyond.y<0||beyond.y>=i32(view.extent.y)){return false;}
 if(any(textureLoad(owners,cut,0).xy!=key)||depthAt(beyond)<=depthAt(cut)){return false;}
 let y=(north.y+south.y)/2;
 return exposedEnd(vec2i(sides.x,y),vec2i(-1,0),key)&&exposedEnd(vec2i(sides.y-1,y),vec2i(1,0),key);
}
@compute @workgroup_size(64) fn curves(@builtin(global_invocation_id) tid:vec3u){
 let pitch=view.extent.z*8u;
 if(tid.x>=pitch){return;}
 let row=tid.y/3u;let sampleY=tid.y%3u;
 let index=(row*pitch+tid.x)*3u+sampleY;

 let slice=regions[index];
 if(slice.x==0u){
  var terminal=vec2u(0);
  if(slice.y!=0u){terminal=terminalFoot(vec2i(i32(tid.x)*2,i32(row)*17+2),intervalKeys[index]);}
  let origin=terminal.x&65535u;
  if(origin!=0u){atomicOr(&command[4u+row*view.extent.z+(origin-1u)/16u],1u<<(24u+tid.x%8u));}
  intervals[index]=vec4u(0,terminal.y,0,terminal.x);return;
 }
 let key=intervalKeys[index];
 let p=vec2i(i32(tid.x)*2,i32(row)*17+2+i32(sampleY)*6);
 let ex=vec2i(1,0);let ey=vec2i(0,1);
 let flatSpan=(slice.x&flatDisc)!=0u;let width=i32(slice.x&0xffffu);
 let mid=p+ex*(width/2);
 let far=p+ex*(width-1);
 var up=0;var down=0;var anchor=mid;var height=0;var lo=0;var hi=0;
 if(flatSpan){
  let rect=rimBounds(p,key,pitch);
  if(rect.z==0){intervals[index]=vec4u(0);return;}
  lo=rect.x;hi=rect.z+1;up=p.y-rect.y;down=rect.w-p.y;
  anchor=(rect.xy+rect.zw)/2;height=up+down+1;
 }else{
  up=p.y-i32(slice.y&65535u);down=i32(slice.y>>16u)-p.y;
  let centre=vec2i(mid.x,p.y+(down-up)/2);
  let edgeX=centre.x-extentFrom(centre,-ex,key,192);
  // All slices reaching the same visible middle elect the widest chord.
  // Ties use scan order. A chord must cross this slice's vertical axis,
  // and most of the shorter vertical span must overlap. Occlusion can
  // cut the middle short while leaving both shoulders visible below it.
  var widest=0;anchor=centre;height=up+down+1;
  let centreRow=centre.y/17;
  for(var r=max(0,centreRow-1);r<=min(i32(view.extent.w)-1,centreRow+1);r++){
   let begin=u32(r)*pitch*3u;
   let stop=min(i32(pitch)-1,min(mid.x/2,edgeX/2+6));
   for(var x=max(0,edgeX/2-3);x<=stop;x++){
    for(var k=0u;k<3u;k++){
     let n=begin+u32(x)*3u+k;
     let chord=regions[n];let w=i32(chord.x&0xffffu);if(((chord.x&flatDisc)!=0u)!=flatSpan){continue;}
     if(w<=widest||x*2+w<=mid.x||any(intervalKeys[n]!=key)){continue;}
     let topY=i32(chord.y&65535u);let botY=i32(chord.y>>16u);
     let overlap=min(p.y+down,botY)-max(p.y-up,topY)+1;
     if(3*overlap<2*min(up+down+1,botY-topY+1)){continue;}
     widest=w;anchor=vec2i(x*2+w/2,(topY+botY)/2);height=botY-topY+1;
    }
   }
  }
  lo=anchor.x-extentFrom(anchor,-ex,key,192);
  hi=anchor.x+extentFrom(anchor,ex,key,192)+1;
 }
 let centreY=anchor.y;
 var count=max(1,(height+select(8,3,flatSpan))/17);
 // Retain the last selected word band within three pixels of a transition.
 let prior=previousCurve(anchor,key);
 if(prior.x>0&&abs(height-17*prior.x)<=select(11,9,flatSpan)){count=prior.x;}
 var first=(2*centreY+17-count*17)/34;
 if(prior.x==count&&abs(2*centreY-(2*prior.y+count)*17)<=21){first=prior.y;}
 let pos=i32(row)-first;
 let measured=hi-lo;
 let broad=select(measured,prior.z,prior.x==count&&abs(prior.z-measured)<=2);
 var left=lo;var right=hi;var travel=vec2i(0);
 if(!flatSpan){
  // Only extend a cap as far as the neighboring visible cross-section.
  let inset=clamp(centreY-p.y,-9,9);
  let inner=mid+inset*ey;
  left=min(p.x,mid.x-extentFrom(inner,-ex,key,192));
  right=max(far.x+1,mid.x+extentFrom(inner,ex,key,192)+1);
  let y0=min(6,up);let y1=min(6,down);
  let start=mid-ey*y0;let end=mid+ey*y1;
  travel=vec2i(extentFrom(start,-ex,key,192)-extentFrom(end,-ex,key,192),
                    extentFrom(start,ex,key,192)-extentFrom(end,ex,key,192))*17/max(1,y0+y1);
 }
 let x0=select(left,lo,count<=3);let x1=select(right,hi,count<=3);
 var l=flank(travel.x,false,up<down);var r=flank(travel.y,true,up<down);
 var centreWord=0u;
 var x=p.x-i32(wordWidth(l))/2;var y=far.x-i32(wordWidth(r))/2;
 // Rank opposing word pairs by the error between observed extents
 // and native advances plus the white space between tangent points.
 let opening=travel.x+travel.y;
 let turn=pos==0||pos==count-1;
 let top=pos==0;
 // Envelope bands use native advances. Keep both sides in the same band.
 let compact=i32(wordWidth(${w('γ')})+wordWidth(${w('⌒ヽ')}));
 let graded=i32(wordWidth(${w('_、--')})+wordWidth(${w('.,_')}))+16;
 let open=broad>=compact+8;
 let isTurn=turn&&(abs(opening)>=3||abs(width-broad)>=3||count<=4);
 // Judge both sides from this frame's elected middle chord. A cut
 // at one end must not suppress the opposite, intact cap or the flanks.
 if(!flatSpan&&turn){
  let north=anchor-ey*((height-1)/2);
  let south=north+ey*(height-1);
  if(!visibleTurn(north,south,vec2i(lo,hi),key,top,count==1)){
   intervals[index]=vec4u(0);return;
  }
 }
 let blank=(u32(right+1)&65535u);
 if(pos<0||pos>=count){
  // Open rims can only suppress strokes of the same owner.
  intervals[index]=vec4u(blank,0,select(0u,1u,flatSpan),0);return;
 }
 if(count==1){
  l=select(${w('(')},${w('（')},broad>=19);r=select(${w(')')},${w('）')},broad>=19);x=x0;y=x1-i32(wordWidth(r));
 }else if(isTurn){
  if(count==2||broad<compact-8){
   l=select(${w('ゝ')},${w('/')},top);
   r=select(${w('ノ')},${w('⌒ヽ')},top);
   if(broad<30){r=select(${w('ノ')},${w('⌒')},top);}
  }else if(count==3&&!open){
   l=select(${w('ゝ')},${w('γ')},top);
   r=select(select(${w('__ノ')},${w('___,ノ')},broad>=compact),${w('⌒ヽ')},top);
  }else if(count==3||(count==4&&broad<compact+12)){
   // A wider opening can carry a separate crown and a joined return.
   l=select(${w('乂')},${w('γ')},top);
   r=select(${w('_乂')},${w('⌒ヽ')},top);
   if(!top&&broad>=compact+6){centreWord=${w('__')};}
   if(count==4){
    l=select(${w('ゝ_')},${w('_‐')},top);
    r=select(${w('_ノ´')},${w('‐_')},top);
    centreWord=select(0u,${w('---')},top);
   }
  }else if(broad<=graded+17){
   l=select(${w("ﾞ'")},${w('_、--')},top);r=select(${w("'゛")},${w('.,_')},top);
   centreWord=select(${w('---')},0u,top);
  }else{
   l=select(${w('｀')},${w(',.')},top);r=select(${w('-‐´')},${w('、')},top);
   centreWord=select(${w('ｰ-')},${w('-─-')},top);
  }
  x=x0;y=x1-i32(wordWidth(r));
 }else if(count<=3){
  l=select(${w('（')},${w('｛')},open);r=select(${w('）')},${w('｝')},open);
  x=lo;y=hi-i32(wordWidth(r));
 }else if(count==4){
  l=select(${w("',")},${w(",'")},pos==1);r=select(${w(",'")},${w("',")},pos==1);
  x=left;y=right-i32(wordWidth(r));
 }else if(count==5&&pos==2&&abs(travel.x)+abs(travel.y)<=6){
  l=${w('（')};r=${w('）')};x=left;y=right-i32(wordWidth(r));
 }
 // Quantizing the envelope can place its center word one row inside
 // the measured rim. Both halves must already have horizontal ink on
 // that same surface before the adjacent row can own the center.
 if(centreWord!=0u){
  let rim=centreY+select(height/2,-((height-1)/2),top);
  if(rim>=0&&rim<i32(view.extent.y)&&u32(rim)/17u!=row){
   let radius=i32(wordWidth(centreWord))/4;
   let size=view.extent.z*view.extent.w;
   var sharedRim=true;
   for(var side=-1;side<=1;side+=2){
    let col=u32((x0+x1)/2+side*radius)/16u;
    if(col>=view.extent.z){sharedRim=false;break;}
    let cell=u32(rim)/17u*view.extent.z+col;
    let t=2u+min(1u,(u32(rim)%17u)/8u);
    let edge=history[strokeSlot(cell,t,false)];
    let fit=history[contourSlot(cell)];
     // A diagonal crossing is not a horizontal rim covering the cap.
     if(edge.w==0u||((edge.w>>25u)&63u)==42u||any(edge.xy!=key)||(fit[t]&65535u)==0u){
     sharedRim=false;break;
    }
    // A competing chord here can still displace the measured edge.
    for(var j=0u;j<24u;j++){if(regions[cell*24u+j].x!=0u){sharedRim=false;break;}}
    // Any slice of this surface in the rim row covers that edge, even one
    // outside the word band, wherever its chord begins.
    for(var k=0;k<3;k++){
     let q=vec2i((x0+x1)/2+side*radius,rim/17*17+2+k*6);
     if(q.y<i32(view.extent.y)&&at(q).w>0.0&&all(textureLoad(owners,q,0).xy==key)){sharedRim=false;break;}
    }
    if(!sharedRim){break;}
   }
   if(sharedRim){centreWord=0u;}
  }
 }
 // A rim this tall has room for its own spokes between the two sides. Glass
 // shows what stands behind it there at every size that has side rows.
 var pair=0u;
 let clear=!flatSpan&&(traitAt(p)&${clearRoundFlag}u)!=0u;
 let hollow=(clear||(flatSpan&&count>=7))&&pos>0&&pos<count-1;
 let need=i32(wordWidth(l)+wordWidth(r))+select(0,i32(wordWidth(centreWord)),centreWord!=0u);
 var middle=(x0+x1-i32(wordWidth(centreWord)))/2;
 if(need>x1-x0){x=min(x,(x0+x1-need)/2);}
 if(centreWord!=0u){y=max(y,middle+i32(wordWidth(centreWord)));}
 // An open rim keeps its two ends. A visible rod or link in front of it takes
 // the free space between them, at its own height and within its own support.
 if(flatSpan&&centreWord==0u){
  let y0=max(p.y-up+2,select(i32(row)*17,0,pos==0));
  let y1=min(p.y+down-2,select(i32(row)*17+16,i32(view.extent.y)-1,pos==count-1));
  let thin=clamp((up+down+1)/4,3,14);
  if(count==2&&((pos==1&&exposedEnd(vec2i(anchor.x,p.y+down),vec2i(0,1),key))||
      (pos==0&&r==${w('⌒ヽ')}))){
   pair=pairedRim(lo,hi,p.y+down,row,key,pos==0);
  }
  let bar=crossbar(lo,hi,y0,y1,thin,key);
  if(hollow){
   if(rimCrossed(lo,1,(hi-lo)/8,y0,y1,thin,key)||rimCrossed(hi-1,-1,(hi-lo)/8,y0,y1,thin,key)){intervals[index]=vec4u(0);return;}
  }else if(bar.w!=0){
   // Rods in front of both sides of a tall rim own this row. Their own
   // strokes then run on unbroken; the other rows still show the rim.
   if(count>=4&&rimCrossed(lo,1,(hi-lo)/8,y0,y1,thin,key)&&rimCrossed(hi-1,-1,(hi-lo)/8,y0,y1,thin,key)){
    intervals[index]=vec4u(blank,0,1u,0);return;
   }
   let begin=max(bar.x,x+i32(wordWidth(l)));
   let space=min(bar.y+1,y)-begin;
   let level=bar.z-i32(row)*17;
   if(level<4){
    if(space>=16){centreWord=select(${w('￣')},${w('￣￣')},space>=32);}
   }else if(level>11){
    if(space>=16){centreWord=select(${w('＿')},${w('＿＿')},space>=32);}
    else if(space>=i32(wordWidth(${w('__')}))){centreWord=${w('__')};}
   }else{
    if(space>=16){centreWord=select(${w('─')},${w('──')},space>=32);}
    else if(space>=8){centreWord=${w('-')};}
   }
   if(centreWord!=0u){middle=begin+(space-i32(wordWidth(centreWord)))/2;}
  }else if(count==2&&pos==1&&p.y+down>=i32(row)*17+11&&
            exposedEnd(vec2i(anchor.x,p.y+down),vec2i(0,1),key)){
   // Nothing crosses this low rim, so its own bottom closes the row.
   let begin=x+i32(wordWidth(l));let space=y-begin;
   if(space>=16){centreWord=select(${w('＿')},${w('＿＿')},space>=32);}
   else if(space>=i32(wordWidth(${w('__')}))){centreWord=${w('__')};}
   if(centreWord!=0u){middle=begin+(space-i32(wordWidth(centreWord)))/2;}
  }
 }
 // Rank visible slices of the same source before emitting a word.
 // Reprojected evidence breaks close ties between current slices only.
 // Never carry an old placement or invent a candidate for a missing slice.
 let cell=row*view.extent.z+tid.x/8u;
 let edgeRecord=history[contourSlot(cell)];
 var retained=false;
 for(var t=2u;t<4u;t++){
  if(l!=0u&&((edgeRecord[t]>>25u)&63u)==l&&all(history[strokeSlot(cell,t,false)].xy==key)){retained=true;}
 }
 let quality=256+select(0,6,retained)-abs(centreY-(first*17+count*17/2))*2-abs(i32(sampleY)-1)*6+min(64,width);
 var contact=vec2u(0);
 if(!flatSpan&&count==1&&measured>=16&&view.light.w==0.0&&(traitAt(p)&${closedRoundFlag | 15}u)==${closedRoundFlag}u){
  contact=crownContact((lo+hi+1)/2,row,key);
 }
 intervals[index]=vec4u(u32(x1+1)|(u32(max(1,quality))<<19u)|(u32(select(0,count,count<=7))<<16u),piece(l,x)|(u32(pos)<<6u),
   select(select(0u,hollowWord,hollow),piece(centreWord,middle),centreWord!=0u)|pair,piece(r,y)|(u32(broad)<<6u));
 if(contact.x!=0u){intervals[index].y|=contact.x;intervals[index].z=contact.y;}
}
`;
