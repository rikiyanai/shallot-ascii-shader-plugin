import grammar from '../../assets/grammar/aahub-role-grammar-3493185-rails.v1.json' with {type:'json'};
import {ROLE_FEATURE_WORDS,compileSphereEnvelopes,ROUND_FLANKS,roundFlankBin} from './grammar/role-bank.ts';
import {stairSpelling} from './grammar/feature.ts';
import {nativeSpacePlan} from './text/native-whitespace.ts';
import type {NativeGlyph} from './native-page.ts';

/** G4 A5 vocabulary residency: the pinned role grammar (role x size x 64 directions x 17 phases,
 * compiled ONCE by `compileRoleFeatureGrammar`, packages/trueff/render/construct/feature.ts, which
 * emits every entry; D9 rails: a level run unbroken over .8 of its span, a steep stroke one solid glyph) and each word's glyphs.
 * Record: [word id, glyphs, advance, row shift, packed, packed, first, last, pen offset (i32), 0, 0, 0].
 * Words: per word [glyphs, 6 addresses, 6 advances, 0]. */
export const SIZES=3,DIRS=64,PHASES=17,RECORD=12,WORD=14,GLYPHS=6;
export interface ResidentVocabulary {readonly table:Uint32Array;readonly words:Uint32Array;readonly rounds:Uint32Array;readonly ladders:Uint32Array;readonly gaps:Uint32Array;readonly curves:Uint32Array;readonly ink:Uint32Array;readonly arches:Uint32Array;readonly flats:Uint32Array}
// Retained level continuation units. A flat course must contain only level
// ink; a role grammar's relaxed fallback can contain an angled terminal or
// an underscore a whole half-row away. Measure these complete native units
// once, independently of a run's visible length and its occlusion fragments.
const FLAT_UNITS=['＿','─','￣'] as const;
export const FLAT_RECORD=4;
function residentFlats(wordIds:ReadonlyMap<string,number>,address:ReadonlyMap<string,number>,glyphs:readonly NativeGlyph[]):Uint32Array{
 const out=new Uint32Array(PHASES*FLAT_RECORD);
 for(let phase=0;phase<PHASES;phase++){
  let best=Infinity,chosen:number[]|undefined;
  for(const text of FLAT_UNITS){
   const glyph=glyphs[address.get(text)!]!,xs=glyph.points.map(p=>p[0]!),ys=glyph.points.map(p=>p[1]!);
   if(!xs.length||Math.max(...ys)-Math.min(...ys)>1||new Set(xs).size/glyph.advance<.8)throw Error(`Broken level continuation ${text}`);
   for(let row=-1;row<=1;row++){
    const error=Math.max(...ys.map(y=>Math.abs(y+row*17-phase)));
    if(error>4.5)continue;
    const score=error+Math.abs(row)*.01;
    if(score<best){best=score;chosen=[wordIds.get(text)!+1,glyph.advance,row>>>0,(-Math.min(...xs))>>>0];}
   }
  }
  if(!chosen)throw Error(`No complete level course at phase ${phase}`);
  out.set(chosen,phase*FLAT_RECORD);
 }
 return out;
}
/** A6 round templates by height in rows (AAHub 【円形・球】 aa[66] 2 rows, aa[60] 3, aa[64] 4, aa[57] 8
 * and its row reductions/extensions 5-9, aa[55]/aa[54] 10-30, compiled once by `compileSphereEnvelopes`): [sizes, then per
 * size rows, first glyph, glyph count, bottom ink Y], then per glyph [pen from the round's centre (i32), row,
 * address, advance]. */
function residentRounds(address:ReadonlyMap<string,number>,glyphs:readonly NativeGlyph[]):Uint32Array{
 const samples=compileSphereEnvelopes().samples,head=[samples.length],marks:number[]=[];
 for(const s of samples){
  head.push(Math.round(s.extent[1]/17),marks.length/4,0,0);let inkBottom=0;
  for(const w of s.words){let pen=w.x;for(const ch of w.text){const a=address.get(ch);if(a===undefined)throw Error(`Round glyph ${ch} is not in the page font`);marks.push((Math.round(pen-s.anchor[0]))>>>0,w.row,a,glyphs[a]!.advance);for(const point of glyphs[a]!.points)inkBottom=Math.max(inkBottom,w.row*17+point[1]!);pen+=glyphs[a]!.advance;}}
  head[head.length-2]=marks.length/4-head[head.length-3]!;head[head.length-1]=Math.ceil(inkBottom);
 }
 return Uint32Array.from([...head,...marks]);
}
/** A5 shallow-slope ladders (G4 A5/A6 item 1): per (falling, rising) x the px a path spends in one
 * row, ONE word climbing the baseline heights (`stairSpelling`: '＿_,..-‐´', mirrored when falling)
 * after a '＿' course that fills the rest of a wide interval: [glyphs, then address, advance pairs]. */
export const LADDER_WIDTHS=1024,LADDER_GLYPHS=64;
/** ...then the anchor glyphs at entry 2 x LADDER_WIDTHS + i: the ticks of a line that ends in the row's upper half or starts in its lower half, the square of a form one row
 * across, the two tone dots, a wave crest (also the arc of a cap), the four corners of a middle course, and the arch of a narrow cap. */
export const STEEP=["'",',','□','.',':','⌒','┌','┐','└','┘','∩','o',';',';:'] as const;
function residentLadders(address:ReadonlyMap<string,number>,glyphs:readonly NativeGlyph[]):Uint32Array{
 const adv=(ch:string)=>glyphs[address.get(ch)!]!.advance,out=new Uint32Array((2*LADDER_WIDTHS+STEEP.length)*(1+2*LADDER_GLYPHS));
 STEEP.forEach((word,i)=>{const at=(2*LADDER_WIDTHS+i)*(1+2*LADDER_GLYPHS),chars=[...word];out[at]=chars.length;
  chars.forEach((ch,k)=>{const a=address.get(ch);if(a===undefined)throw Error(`Steep glyph ${ch} is not in the page font`);out[at+1+2*k]=a;out[at+2+2*k]=adv(ch);});});
 for(const rising of [false,true])for(let width=0;width<LADDER_WIDTHS;width++){
  const stair=stairSpelling(rising,width,adv),course:string[]=[];
  let rest=width-stair.reduce((n,ch)=>n+adv(ch),0);while(rest>=adv('＿')&&course.length+stair.length<LADDER_GLYPHS){course.push('＿');rest-=adv('＿');}
  const chars=rising?[...course,...stair]:[...stair,...course],at=(+rising*LADDER_WIDTHS+width)*(1+2*LADDER_GLYPHS);
  out[at]=chars.length;chars.forEach((ch,k)=>{out[at+1+2*k]=address.get(ch)!;out[at+2+2*k]=adv(ch);});
 }
 return out;
}
/** Page placement, compiled once by the rule of `compileRoleFeatureGrammar` (feature.ts, 'Page-placement lookup'): per leading
 * state (0 after a glyph, 1 at the row's start) and wanted gap, the nearest gap native spaces spell, within 11 px. */
export const GAP_WIDTH=2048;
function residentGaps():Uint32Array{
 const gaps=new Uint32Array(2*(GAP_WIDTH+1));
 for(let leading=0;leading<2;leading++)for(let wanted=0;wanted<=GAP_WIDTH;wanted++)for(let d=0;d<=11;d++){
  if(wanted>=d&&nativeSpacePlan(wanted-d,0,!!leading)){gaps[leading*(GAP_WIDTH+1)+wanted]=wanted-d;break;}
  if(nativeSpacePlan(wanted+d,0,!!leading)){gaps[leading*(GAP_WIDTH+1)+wanted]=wanted+d;break;}
 }
 return gaps;
}
/** Open curved passages from the same retained flank vocabulary as A6's
 * whole rounds. Each complete passage fixes its row words before playback;
 * runtime selects one passage by its end leans and height, never fits glyphs.
 * Curved passages use the open/staircase flank entries, not upright columns. */
export const CURVE_MAX_ROWS=64,CURVE_LEVELS=5,CURVE_STRIDE=CURVE_MAX_ROWS*(CURVE_MAX_ROWS+1)/2-1;
const CURVE_LEANS=[-24,-8,0,8,24] as const;
function residentCurves(wordIds:ReadonlyMap<string,number>):Uint32Array{
 const out=new Uint32Array(2*CURVE_LEVELS**3*CURVE_STRIDE);
 for(let side=0;side<2;side++)for(let first=0;first<CURVE_LEVELS;first++)for(let middle=0;middle<CURVE_LEVELS;middle++)for(let last=0;last<CURVE_LEVELS;last++){
  const shape=((side*CURVE_LEVELS+first)*CURVE_LEVELS+middle)*CURVE_LEVELS+last;
  for(let rows=2;rows<=CURVE_MAX_ROWS;rows++){let upright=-9;for(let row=0;row<rows;row++){
   const t=row/(rows-1),head=t<=.5?CURVE_LEANS[first]!:CURVE_LEANS[middle]!,tail=t<=.5?CURVE_LEANS[middle]!:CURVE_LEANS[last]!;
   const lean=head+(tail-head)*(t<=.5?t*2:(t-.5)*2);
   const bend=tail===head?side:tail>head?0:1;
   const flank=bend===0?ROUND_FLANKS.left:ROUND_FLANKS.right;
   // The same aa[55]/aa[54] rule as whole rounds: one upright may
   // carry a nearly vertical side, then an open turn on the next row.
   const up=Math.abs(lean)<=1.5&&row-upright>1;if(up)upright=row;
   const text=flank[roundFlankBin(bend===0?-lean:lean,up,row*2<rows)]!;
   out[shape*CURVE_STRIDE+(rows-1)*rows/2-1+row]=wordIds.get(text)!;
  }}
 }
 return out;
}
/** Whole shallow cap/return passages. These are complete retained role-bank
 * words, measured and ordered once for width, rise and native row phase.
 * A displayed frame only reads one record for its complete source arch. */
// Compact reductions of the cap and returning courses in the retained
// AAHub sphere rows (aa[55]/aa[54], compileSphereEnvelopes): comma/bar/comma
// over the opposing accent/bar/underscore return. Each is one native word;
// the centre grows by whole bars rather than selecting isolated end glyphs.
const ARCH_COURSES=[',.-､',',.--､',',.-‐､',',─､',',─-､','｀ｰ´','｀ｰ‐´','｀ｰ-‐´','ｰ＿ｰ','ヽ_ノ','､_,','､__,','､＿,'] as const;
export const ARCH_WIDTH_MIN=6,ARCH_WIDTH_MAX=64,ARCH_HEIGHT_MAX=14,ARCH_RECORD=3;
export const ARCH_WIDTHS=ARCH_WIDTH_MAX-ARCH_WIDTH_MIN+1,ARCH_PROFILES=2*ARCH_WIDTHS*ARCH_HEIGHT_MAX*PHASES;
function residentArches(wordIds:ReadonlyMap<string,number>,address:ReadonlyMap<string,number>,glyphs:readonly NativeGlyph[]):Uint32Array{
 const candidates:{id:number;direction:number;points:number[][];lo:number[];hi:number[]}[]=[];
 const strokes=new Set([...'⌒∩∪へヘﾍ＾^γゝノンヽ乂_＿／＼‐─ー—－-']);
 const caps=new Set([...ARCH_COURSES,...ROLE_FEATURE_WORDS.filter(word=>word.roles.some(role=>role==='rim_cap'||role==='return_base')).map(word=>word.text)]);
 for(const [text,id]of wordIds){
  if(/[;:；：]/u.test(text)||![...text].some(ch=>strokes.has(ch)))continue;
  if(!caps.has(text))continue;
  const points:number[][]=[];let pen=0;
  for(const ch of text){const glyph=glyphs[address.get(ch)!]!;for(const p of glyph.points)points.push([pen+p[0]!,p[1]!]);pen+=glyph.advance;}
  if(!points.length)continue;const lo=[Math.min(...points.map(p=>p[0]!)),Math.min(...points.map(p=>p[1]!))],hi=[Math.max(...points.map(p=>p[0]!)),Math.max(...points.map(p=>p[1]!))],width=hi[0]!-lo[0]!;
  if(width<ARCH_WIDTH_MIN-2||width>ARCH_WIDTH_MAX+6||hi[1]!-lo[1]!<1)continue;
  const mean=(from:number,to:number)=>{const slice=points.filter(p=>p[0]!>=from&&p[0]!<=to);return slice.length?slice.reduce((n,p)=>n+p[1]!,0)/slice.length:NaN;};
  const edge=Math.max(1,width*.1),left=mean(lo[0]!,lo[0]!+edge),right=mean(hi[0]!-edge,hi[0]!),middle=mean(lo[0]!+width*.4,lo[0]!+width*.6);
  if(!Number.isFinite(left+right+middle)||Math.abs(left-right)>4)continue;
  const direction=middle<Math.min(left,right)-.75?0:middle>Math.max(left,right)+.75?1:-1;if(direction<0)continue;
  candidates.push({id,direction,points,lo,hi});
 }
 const out=new Uint32Array(ARCH_PROFILES*ARCH_RECORD);
 for(let direction=0;direction<2;direction++)for(let width=ARCH_WIDTH_MIN;width<=ARCH_WIDTH_MAX;width++)for(let height=1;height<=ARCH_HEIGHT_MAX;height++)for(let phase=0;phase<PHASES;phase++){
  let best=Infinity,chosen:readonly number[]|undefined;
  for(const c of candidates){
   const span=c.hi[0]!-c.lo[0]!,rise=c.hi[1]!-c.lo[1]!;
   if(c.direction!==direction||Math.abs(span-width)>10||Math.abs(rise-height)>3)continue;
   const dx=Math.round((width-span)/2-c.lo[0]!),row=Math.round((phase-c.lo[1]!)/17),endY=phase+(direction===0?height:0);// Native turns have a spatial end, not the mean height of their edge.
   // Permit the same half-glyph reach as path placement while retaining
   // the complete word and the stricter five-pixel whole-arch ink bound.
   if([0,width].some(x=>!c.points.some(p=>Math.hypot(p[0]!+dx-x,p[1]!+row*17-endY)<=8)))continue;let error=0,furthest=0;
   for(const point of c.points){const t=Math.max(0,Math.min(1,(point[0]!+dx)/width)),arc=(2*t-1)**2,expected=phase+height*(direction===0?arc:1-arc),d=point[1]!+row*17-expected;error+=d*d;furthest=Math.max(furthest,Math.abs(d));}
   if(furthest>5)continue;const score=error/c.points.length+furthest*.5+Math.abs(span-width)*.75+Math.abs(rise-height)*.5;
   if(score<best){best=score;chosen=[c.id+1,dx>>>0,row>>>0];}
  }
  if(chosen){const index=(((direction*ARCH_WIDTHS+width-ARCH_WIDTH_MIN)*ARCH_HEIGHT_MAX+height-1)*PHASES+phase)*ARCH_RECORD;out.set(chosen,index);}
 }
 return out;
}
// AAHub Madonna res424's retained ::し veil turn supplies the returning
// outline. Its continuation grows by one native short bar, just as other
// returning courses grow by whole units; the tone colons are a separate role.
const HOOK_COURSES=['し','し‐','しｰ'] as const;
export const HOOK_WIDTH_MIN=6,HOOK_WIDTH_MAX=32,HOOK_HEIGHT_MIN=6,HOOK_HEIGHT_MAX=14;
export const HOOK_WIDTHS=HOOK_WIDTH_MAX-HOOK_WIDTH_MIN+1,HOOK_HEIGHTS=HOOK_HEIGHT_MAX-HOOK_HEIGHT_MIN+1,HOOK_PROFILES=HOOK_WIDTHS*HOOK_HEIGHTS*PHASES,HOOK_AT=ARCH_PROFILES*ARCH_RECORD;
function residentHooks(wordIds:ReadonlyMap<string,number>,address:ReadonlyMap<string,number>,glyphs:readonly NativeGlyph[]):Uint32Array{
 const candidates=HOOK_COURSES.map(text=>{
  const points:number[][]=[];let pen=0;for(const ch of text){const g=glyphs[address.get(ch)!]!;for(const p of g.points)points.push([pen+p[0]!,p[1]!]);pen+=g.advance;}
  return {id:wordIds.get(text)!,points,lo:[Math.min(...points.map(p=>p[0]!)),Math.min(...points.map(p=>p[1]!))],hi:[Math.max(...points.map(p=>p[0]!)),Math.max(...points.map(p=>p[1]!))]};
 });
 const out=new Uint32Array(HOOK_PROFILES*ARCH_RECORD),a=2+Math.SQRT2,b=1.5+Math.SQRT2;
 const distance=(x:number,y:number,course:readonly number[][])=>{
  let nearest=Infinity;for(let i=1;i<course.length;i++){const p=course[i-1]!,q=course[i]!,dx=q[0]!-p[0]!,dy=q[1]!-p[1]!,t=Math.max(0,Math.min(1,((x-p[0]!)*dx+(y-p[1]!)*dy)/(dx*dx+dy*dy)));nearest=Math.min(nearest,Math.hypot(x-p[0]!-t*dx,y-p[1]!-t*dy));}return nearest;
 };
 for(let width=HOOK_WIDTH_MIN;width<=HOOK_WIDTH_MAX;width++)for(let height=HOOK_HEIGHT_MIN;height<=HOOK_HEIGHT_MAX;height++)for(let phase=0;phase<PHASES;phase++){
  const course=Array.from({length:33},(_,i)=>{const t=i/32;return [width*t*t,phase+height*(a*t-b*t*t)];});let best=Infinity,chosen:readonly number[]|undefined;
  for(const c of candidates){
   const span=c.hi[0]!-c.lo[0]!,rise=c.hi[1]!-c.lo[1]!;if(Math.abs(span-width)>6||Math.abs(rise-height)>3)continue;
   const dx=-c.lo[0]!,row=Math.round((phase-c.lo[1]!)/17);
   if([[0,phase],[width,phase+height*.5]].some(([x,y])=>!c.points.some(p=>Math.hypot(p[0]!+dx-x!,p[1]!+row*17-y!)<=6)))continue;
   let error=0,furthest=0;for(const p of c.points){const d=distance(p[0]!+dx,p[1]!+row*17,course);error+=d*d;furthest=Math.max(furthest,d);}if(furthest>5)continue;
   const score=error/c.points.length+furthest*.5+Math.abs(span-width)*.75+Math.abs(rise-height)*.5;
   if(score<best){best=score;chosen=[c.id+1,dx>>>0,row>>>0];}
  }
  if(chosen)out.set(chosen,((width-HOOK_WIDTH_MIN)*HOOK_HEIGHTS+height-HOOK_HEIGHT_MIN)*PHASES*ARCH_RECORD+phase*ARCH_RECORD);
 }
 return out;
}
export function residentVocabulary(glyphs:readonly NativeGlyph[]):ResidentVocabulary{
 const address=new Map<string,number>();
 glyphs.forEach((g,i)=>{const s=[...g.text];while(s.length>1&&s.at(-1)===' ')s.pop();const t=s.length===1?s[0]!:g.text;if(!address.has(t))address.set(t,i);});
 const curveWords=[...new Set([...ROUND_FLANKS.left,...ROUND_FLANKS.right])];
 const spellings=ROLE_FEATURE_WORDS.map(w=>w.text);for(const text of [...curveWords,...ARCH_COURSES,...HOOK_COURSES,...FLAT_UNITS])if(!spellings.includes(text))spellings.push(text);
 const wordIds=new Map(spellings.map((text,i)=>[text,i]));
 const table=Uint32Array.from(grammar.instructions as number[]),words=new Uint32Array(spellings.length*WORD);
 spellings.forEach((text,i)=>[...text].forEach((ch,k)=>{
  const a=address.get(ch);if(a===undefined||k>=GLYPHS)throw Error(`Grammar word ${text} is not in the page font or over ${GLYPHS} glyphs`);
  words[i*WORD]=k+1;words[i*WORD+1+k]=a;words[i*WORD+1+GLYPHS+k]=glyphs[a]!.advance;}));
 // Curved passages share the whole-round ink anchor. Proportional advance
 // includes side bearings and is not the visible stroke's centre: e.g. a
 // comma/accent pair would otherwise drift sideways from its own course.
 for(let i=0;i<spellings.length;i++){
  let pen=0,sum=0,count=0;
  for(const ch of spellings[i]!){const glyph=glyphs[address.get(ch)!]!;for(const point of glyph.points){sum+=pen+point[0]!+.5;count++;}pen+=glyph.advance;}
  words[i*WORD+WORD-1]=(-Math.round(count?sum/count:pen/2))>>>0;
 }
 if(grammar.recordWords!==RECORD||grammar.directions!==DIRS||grammar.phases!==PHASES||table.length!==4*SIZES*DIRS*PHASES*RECORD)throw Error('Role grammar layout changed');
 for(let at=0;at<table.length;at+=RECORD)if(!table[at])throw Error('Role grammar has an empty entry; recompile it (every entry is emitted)');
 const ink=new Int32Array(glyphs.length*4);
 glyphs.forEach((glyph,i)=>{if(!glyph.points.length)return;ink.set([
  Math.floor(Math.min(...glyph.points.map(p=>p[0]!))),Math.floor(Math.min(...glyph.points.map(p=>p[1]!))),
  Math.ceil(Math.max(...glyph.points.map(p=>p[0]!))+1),Math.ceil(Math.max(...glyph.points.map(p=>p[1]!))+1)],4*i);});
 const arches=residentArches(wordIds,address,glyphs),hooks=residentHooks(wordIds,address,glyphs),turns=new Uint32Array(arches.length+hooks.length);turns.set(arches);turns.set(hooks,arches.length);
 return {table,words,rounds:residentRounds(address,glyphs),ladders:residentLadders(address,glyphs),gaps:residentGaps(),curves:residentCurves(wordIds),ink:new Uint32Array(ink.buffer),arches:turns,flats:residentFlats(wordIds,address,glyphs)};
}
