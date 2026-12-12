import {weldSourceVertices,SOURCE_WELD_TOLERANCE} from './source-complex.ts';
import {SOURCE_GEOMETRY_ROLES,validateSourceConstruction,type SourceConstruction,type RigidSourceFeatures,type SourcePathFeature} from './source-construction.ts';

type Point=readonly [number,number,number];
/** Part label word, the same layout on a section, a band and a chain:
 *  bit 0 PART_LIMB  the chain is an elongated tube: every section closed and
 *                   un-nested, length >= PART_LIMB_ELONGATION x mean width;
 *  bit 1 PART_FORK  (bands only) the band joins three or more sections;
 *  bit 2 PART_ROOT  a free chain end that reaches the source's support plane
 *                   (lowest source Y, within PART_ROOT_PLANE of the Y extent);
 *  bit 3 PART_CAP   any other free chain end;
 *  bits 8..31       chain id + 1 (0: no chain, e.g. a fork band).
 * A chain is the run of sections joined by one-below/one-above bands, so it
 * ends at a fork, an arch or a free end. A section whose two ends are both
 * free (a post, a stump) carries both end bits it earns. The resident packet
 * stores the word unchanged (compiled-construction-topology.ts,
 * TOPOLOGY_SECTION_LABEL_WORD / TOPOLOGY_BAND_LABEL_WORD). */
export const PART_LIMB=1,PART_FORK=2,PART_ROOT=4,PART_CAP=8,PART_CHAIN_SHIFT=8;
/** A tube twice as long as it is wide is a limb. A cube measures about .8 and
 * a sphere about 1 by the same measure, so neither becomes one. */
export const PART_LIMB_ELONGATION=2;
/** A free end within this share of the source's Y extent above its lowest
 * point stands on the support plane (root flares do not end at one height). */
export const PART_ROOT_PLANE=.02;
export interface PartChain {
 readonly id:number;readonly sections:readonly number[];readonly bands:readonly number[];
 /** LIMB plus the end bits of its sections. */
 readonly labels:number;readonly length:number;readonly width:number;
}
export interface PartMesh {
 readonly positions:Float32Array;readonly indices:Uint32Array;
 /** Published ORIGINAL face adjacency. This is not a proximity weld. */
 readonly adjacency?:{readonly offsets:Uint32Array;readonly faces:Uint32Array};
}
export interface PartSample {readonly a:number;readonly b:number;readonly t:number}
export interface PartSection {
 readonly id:number;readonly component:number;readonly level:number;readonly samples:readonly PartSample[];
 readonly segments:readonly (readonly [number,number,number])[];
 readonly faces:readonly number[];readonly closed:boolean;readonly center:Point;
 /** Preserve nested holes/islands in one surface component. Nesting alone
  * does not make this section a publishable closed solid or a separate limb. */
 readonly inside?:number;
 /** Part label word (PART_LIMB | PART_ROOT | PART_CAP | chain). */
 readonly labels?:number;
 /** BOUNDARY-LINE JOIN ALIASES (perf-impl-187 boundaryLineJoins): each
  * original sample a section sample absorbed from a coincident boundary edge
  * of another component, with ITS OWN carrying edge (a<b), its own declared
  * fraction t from a, and that boundary edge's one face. `sample` indexes this
  * section's samples. Absent when nothing was joined. Consumers attach the
  * alias edge to the shared sample; they never copy the representative's
  * fraction onto it. */
 readonly aliases?:readonly {readonly sample:number;readonly a:number;readonly b:number;readonly t:number;readonly face:number}[];
}
export interface PartBand {
 readonly id:number;readonly lower:readonly number[];readonly upper:readonly number[];
 readonly faces:readonly number[];readonly criticalVertices:readonly number[];
 /** Part label word (PART_LIMB | PART_FORK | PART_ROOT | PART_CAP | chain). */
 readonly labels?:number;
}
/** FREE-END CAP REGION: the source surface beyond a section on a side with
 * no band (the first or last station: no slab lies beyond it). Its faces are
 * the section's own faces (they straddle its level) plus every face wholly on
 * that side reached from them by shared original edges. A region together with
 * the bands, never a band: bands stay the slabs between stations. */
export interface PartCap {
 readonly id:number;readonly section:number;readonly side:-1|1;
 /** Sorted ascending. */
 readonly faces:readonly number[];
}
export interface MeshPartGraph {
 readonly axis:Point;readonly origin:Point;
 readonly sections:readonly PartSection[];readonly bands:readonly PartBand[];
 readonly levels:readonly number[];readonly vertexRepresentatives:Uint32Array;
 readonly chains?:readonly PartChain[];
 /** Free-end cap regions (PartCap); with the bands they are the source
  * regions a fill beside a section can lie on. */
 readonly caps?:readonly PartCap[];
 /** The height function the sections are level sets of: per source vertex,
  * dot(rest position - origin, axis) (valid on every referenced vertex; a
  * triangle reads it at its corners' representatives). On one triangle the
  * sections cut where the linear interpolation of its corner heights meets
  * a level; a band holds the slab [lower level, upper level) of its faces,
  * an upper cap [level, +inf), a lower cap (-inf, level). */
 readonly heights?:Float64Array;
}
const dot=(a:readonly number[],b:readonly number[])=>a[0]!*b[0]!+a[1]!*b[1]!+a[2]!*b[2]!;
const sub=(a:Point,b:Point):Point=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const cross=(a:Point,b:Point):Point=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const length=(a:Point)=>Math.hypot(...a);
const unit=(a:Point):Point=>{const n=length(a);return n?[a[0]/n,a[1]/n,a[2]/n]:[0,1,0];};
export function partPoint(mesh:Pick<PartMesh,'positions'>,sample:PartSample):Point{
 const p=mesh.positions;return [0,1,2].map(k=>p[sample.a*3+k]!*(1-sample.t)+p[sample.b*3+k]!*sample.t) as unknown as Point;
}
function linkComponents(neighbors:ReadonlySet<number>,edges:readonly (readonly [number,number])[],keep:(v:number)=>boolean):number{
 const parent=new Map([...neighbors].filter(keep).map(v=>[v,v]));
 const root=(v:number):number=>{let p=v;while(parent.get(p)!==p)p=parent.get(p)!;return p;};
 for(const [a,b]of edges)if(parent.has(a)&&parent.has(b)){const x=root(a),y=root(b);parent.set(Math.max(x,y),Math.min(x,y));}
 return new Set([...parent.keys()].map(root)).size;
}

/** Output-sensitive source-interval index. Independent monotone cursors
 * share the immutable ordering (section points and connecting slabs), not
 * mutable sweep state. Returned IDs preserve the original source order. */
function spanIndex(low:Float64Array,high:Float64Array):()=>((lo:number,hi:number)=>Generator<void,readonly number[]>){
 const starts=Uint32Array.from({length:low.length},(_,i)=>i).sort((a,b)=>low[a]!-low[b]!||a-b);
 const ends=Uint32Array.from({length:high.length},(_,i)=>i).sort((a,b)=>high[a]!-high[b]!||a-b);
 return ()=>{
  const active=new Set<number>();let first=0,last=0;
  return function*(lo:number,hi:number):Generator<void,readonly number[]>{
   // Exactly the original open-interval predicate: high > lo && low < hi.
   // Flat faces/edges and endpoints on a section keep their old treatment.
   while(first<starts.length&&low[starts[first]!]!<hi){const id=starts[first++]!;if(high[id]!>lo)active.add(id);yield;}
   while(last<ends.length&&high[ends[last]!]!<=lo){active.delete(ends[last++]!);yield;}
   return [...active].sort((a,b)=>a-b);
  };
 };
}

/** perf-impl-187: two boundary edges are one line when their unit directions
 * agree within this sine (float32-authored sheets that meet along a shared
 * corner line), plus twice the positional tolerance over the shorter edge. */
export const PART_BOUNDARY_LINE_SINE=1e-4;
/** perf-impl-187 boundary-line joins at one level (see the station loop).
 * Candidates are samples on a welded boundary edge (exactly one face). Two
 * candidates join when their face components differ, their positions agree
 * within `tolerance` (the weld tolerance scaled to float32 source precision),
 * and their edges are parallel within PART_BOUNDARY_LINE_SINE. Only a mutual,
 * unique partnership joins; any sample with two or more partners keeps its
 * own end (three sheets on one line are ambiguous, never guessed). Returns an
 * alias per sample (the lower id of a joined pair, else itself). */
function* boundaryLineJoins(samples:readonly PartSample[],triangles:readonly (readonly number[])[],edges:ReadonlyMap<string,{readonly faces:readonly number[]}>,faceRoot:(f:number)=>number,point:(v:number)=>Point,tolerance:number):Generator<void,Uint32Array>{
 const alias=Uint32Array.from({length:samples.length},(_,i)=>i);
 const candidates:{id:number;q:Point;d:Point;n:number;component:number}[]=[];
 for(const [id,sample]of samples.entries()){
  const edge=edges.get(`${sample.a}/${sample.b}`);if(!edge||edge.faces.length!==1)continue;
  const a=point(sample.a),b=point(sample.b),d=sub(b,a),n=length(d);if(!(n>0))continue;
  candidates.push({id,q:[a[0]+d[0]*sample.t,a[1]+d[1]*sample.t,a[2]+d[2]*sample.t],d:[d[0]/n,d[1]/n,d[2]/n],n,component:faceRoot(edge.faces[0]!)});
  yield;
 }
 if(candidates.length<2||!triangles.length)return alias;
 const size=tolerance*2,cell=(x:number)=>Math.floor(x/size),grid=new Map<string,number[]>();
 for(const [index,c]of candidates.entries()){const key=`${cell(c.q[0])},${cell(c.q[1])},${cell(c.q[2])}`;const list=grid.get(key);if(list)list.push(index);else grid.set(key,[index]);}
 const partners=candidates.map(()=>[] as number[]);
 for(const [index,c]of candidates.entries()){
  const [x,y,z]=[cell(c.q[0]),cell(c.q[1]),cell(c.q[2])];
  for(let i=x-1;i<=x+1;i++)for(let j=y-1;j<=y+1;j++)for(let k=z-1;k<=z+1;k++)for(const other of grid.get(`${i},${j},${k}`)??[]){
   if(other===index)continue;const o=candidates[other]!;if(o.component===c.component)continue;
   if(Math.abs(o.q[0]-c.q[0])>tolerance||Math.abs(o.q[1]-c.q[1])>tolerance||Math.abs(o.q[2]-c.q[2])>tolerance)continue;
   // One line: directions agree within the authored-precision sine, widened by
   // the positional tolerance over the shorter edge (a short float32 edge's
   // direction is only as exact as its endpoints).
   if(length(cross(c.d,o.d))>PART_BOUNDARY_LINE_SINE+2*tolerance/Math.min(c.n,o.n))continue;
   partners[index]!.push(other);
  }
  yield;
 }
 for(const [index,list]of partners.entries()){
  if(list.length!==1)continue;const other=list[0]!;if(other<index||partners[other]!.length!==1||partners[other]![0]!==index)continue;
  const a=candidates[index]!.id,b=candidates[other]!.id;alias[Math.max(a,b)]=Math.min(a,b);
 }
 return alias;
}

/** Source-space section graph, compiled once per immutable geometry revision.
 * Cross-section loops are GUIDES, never a row of circles to publish. Bands
 * retain split/merge incidence, source faces and nested holes, so articulation
 * must build the entire fork/attachment rather than cap each branch alone.
 * No camera, screen grid, glyph bank, asset name or fitted image participates.
 */
export function* meshPartWork(mesh:PartMesh,sourceWeld?:Uint32Array):Generator<void,MeshPartGraph>{
 const {positions:p,indices:ix,adjacency}=mesh,vertexCount=p.length/3,faceCount=ix.length/3;
 if(!Number.isInteger(vertexCount)||!Number.isInteger(faceCount))throw Error('Part source has an incomplete triangle extent');
 const point=(v:number):Point=>[p[v*3]!,p[v*3+1]!,p[v*3+2]!];
 const parent=Uint32Array.from({length:vertexCount},(_,i)=>i),used=new Set<number>();
 const root=(v:number):number=>{let r=v;while(parent[r]!==r)r=parent[r]!;while(parent[v]!==v){const next=parent[v]!;parent[v]=r;v=next;}return r;};
 const join=(a:number,b:number)=>{a=root(a);b=root(b);parent[Math.max(a,b)]=Math.min(a,b);};
 let area=0;const mean=[0,0,0],moment=new Float64Array(9);
 for(let f=0;f<faceCount;f++){
  const vertices=[ix[f*3]!,ix[f*3+1]!,ix[f*3+2]!];
  if(vertices.some(v=>v>=vertexCount))throw Error('Part source index is outside its vertex stream');
  vertices.forEach(v=>used.add(v));const q=vertices.map(point),weight=length(cross(sub(q[1]!,q[0]!),sub(q[2]!,q[0]!)))/2;
  if(weight){const sum=[0,1,2].map(k=>q[0]![k]!+q[1]![k]!+q[2]![k]!);area+=weight;
   for(let i=0;i<3;i++){mean[i]!+=weight*sum[i]!/3;for(let j=0;j<3;j++)moment[i*3+j]!+=weight*(sum[i]!*sum[j]!+q.reduce((n,v)=>n+v[i]!*v[j]!,0))/12;}}
  yield;
 }
 if(!area)throw Error('Part source has no surface area');
 const origin=mean.map(v=>v/area) as unknown as Point,cov=Array.from(moment,(v,k)=>v/area-origin[Math.floor(k/3)]!*origin[k%3]!);
 // A surface-area principal axis is independent of tessellation density and
 // camera pose. Canonical sign prevents a rigid turn from renaming branches.
 let axis:Point=[0,1,0];const major=[0,1,2].sort((a,b)=>cov[b*3+b]!-cov[a*3+a]!)[0]!;axis=[0,0,0].map((_,i)=>Number(i===major)) as unknown as Point;
 for(let step=0;step<32;step++){axis=unit([0,1,2].map(i=>cov[i*3]!*axis[0]+cov[i*3+1]!*axis[1]+cov[i*3+2]!*axis[2]) as unknown as Point);yield;}
 const sign=[0,1,2].sort((a,b)=>Math.abs(axis[b]!)-Math.abs(axis[a]!))[0]!;if(axis[sign]!<0)axis=axis.map(v=>-v) as unknown as Point;
 // P0's separately indexed triangles retain their published face relation.
 // Match CORNERS inside an already related pair sharing a whole edge. The
 // rest-position weld below joins the remaining position-equal corners.
 if(adjacency){
  if(adjacency.offsets[0]!==0||adjacency.offsets.at(-1)!==adjacency.faces.length)throw Error('Part source adjacency extent is invalid');
  for(let e=0;e+1<adjacency.offsets.length;e++){
   const first=adjacency.offsets[e]!,last=adjacency.offsets[e+1]!;
   if(last<first||last>adjacency.faces.length)throw Error('Part source adjacency range is invalid');
   for(let a=first;a<last;a++)for(let b=a+1;b<last;b++){
    const fa=adjacency.faces[a]!,fb=adjacency.faces[b]!;if(fa>=faceCount||fb>=faceCount)throw Error('Part source adjacency names an absent face');
    const matches:[number,number][]=[];
    for(let i=0;i<3;i++)for(let j=0;j<3;j++){const x=ix[fa*3+i]!,y=ix[fb*3+j]!;if([0,1,2].every(k=>Math.abs(p[x*3+k]!-p[y*3+k]!)<=1e-6))matches.push([x,y]);}
    if(matches.length>=2)for(const [x,y]of matches)join(x,y);
    yield;
   }
  }
 }
 // Position-equal corners are one vertex of the surface (the same welded
 // identity the source complex compiles). Without it a mesh exported as
 // triangle soup had no shared vertex at all: every triangle was its own
 // open section and band, and no limb, fork or end could be found.
 // The registration owner already compiled this exact rest-position weld.
 // Published adjacency above still contributes its distinct authorized joins.
 const weld=sourceWeld??weldSourceVertices(p);
 for(let v=0;v<vertexCount;v++){if(weld[v]!==v)join(v,weld[v]!);yield;}
 const representatives=Uint32Array.from({length:vertexCount},(_,i)=>root(i)),height=new Float64Array(vertexCount);
 let low=Infinity,high=-Infinity;for(const v of used){height[v]=dot(sub(point(v),origin),axis);low=Math.min(low,height[v]!);high=Math.max(high,height[v]!);yield;}
 const epsilon=Math.max(1,Math.abs(low),Math.abs(high))*Number.EPSILON*64;
 // perf-impl-187: boundary-line join tolerance. Sources are float32; two
 // samples on one authored line agree to a few float32 ulps of the coordinate
 // magnitude, never coarser than the vertex weld's own tolerance.
 let magnitude=1;for(const v of used)for(let k=0;k<3;k++)magnitude=Math.max(magnitude,Math.abs(p[v*3+k]!));
 const lineTolerance=Math.max(SOURCE_WELD_TOLERANCE,magnitude*2**-20);
 const links=new Map<number,{neighbors:Set<number>;edges:[number,number][]}>(),edges=new Map<string,{a:number;b:number;faces:number[]}>();
 const triangles:readonly number[][]=Array.from({length:faceCount},(_,f)=>[representatives[ix[f*3]!]!,representatives[ix[f*3+1]!]!,representatives[ix[f*3+2]!]!]);
 const faceLow=new Float64Array(faceCount),faceHigh=new Float64Array(faceCount);
 for(let f=0;f<faceCount;f++){
  const tri=triangles[f]!;faceLow[f]=Math.min(...tri.map(v=>height[v]!));faceHigh[f]=Math.max(...tri.map(v=>height[v]!));
  for(let k=0;k<3;k++){
   const v=tri[k]!,a=tri[(k+1)%3]!,b=tri[(k+2)%3]!,link=links.get(v)??{neighbors:new Set<number>(),edges:[]};link.neighbors.add(a);link.neighbors.add(b);link.edges.push([a,b]);links.set(v,link);
   const x=Math.min(v,a),y=Math.max(v,a),key=`${x}/${y}`,edge=edges.get(key)??{a:x,b:y,faces:[]};edge.faces.push(f);edges.set(key,edge);
  }
  yield;
 }
 const faceParent=Uint32Array.from({length:faceCount},(_,i)=>i);
 const faceRoot=(f:number):number=>{let r=f;while(faceParent[r]!==r)r=faceParent[r]!;while(faceParent[f]!==f){const n=faceParent[f]!;faceParent[f]=r;f=n;}return r;};
 for(const edge of edges.values()){for(let i=1;i<edge.faces.length;i++){const a=faceRoot(edge.faces[0]!),b=faceRoot(edge.faces[i]!);faceParent[Math.max(a,b)]=Math.min(a,b);}yield;}
 const critical=new Map<number,number[]>();
 for(const [v,link]of links){
  const h=height[v]!,below=linkComponents(link.neighbors,link.edges,n=>height[n]!<h-epsilon),above=linkComponents(link.neighbors,link.edges,n=>height[n]!>h+epsilon);
  if(below!==1||above!==1){const group=critical.get(h)??[];group.push(v);critical.set(h,group);}yield;
 }
 const levels=[...new Set([low,...critical.keys(),high])].sort((a,b)=>a-b).filter((h,i,a)=>i===0||h-a[i-1]!>epsilon);
 const sections:PartSection[]=[],stations:PartSection[][]=[],sectionStation:number[]=[];
 const basis=unit(cross(axis,Math.abs(axis[0])<.8?[1,0,0]:[0,0,1])),vertical=cross(axis,basis);
 const faceSpans=spanIndex(faceLow,faceHigh),sectionFaces=faceSpans();
 for(let station=0;station+1<levels.length;station++){
  // A non-vertex regular value avoids making a flat source face into a
  // fictitious contour. It is intrinsic, not a screen-space sampling grid.
  const level=levels[station]!+(levels[station+1]!-levels[station]!)*(Math.SQRT2-1);
  const samples:PartSample[]=[],sampleKeys=new Map<string,number>(),segments:[number,number,number][]=[],incidence=new Map<number,number[]>();
  for(const f of yield* sectionFaces(level,level)){
   if(faceLow[f]!<level&&faceHigh[f]!>level){
    const hits:number[]=[];
    for(let k=0;k<3;k++){
     const a=triangles[f]![k]!,b=triangles[f]![(k+1)%3]!,ha=height[a]!,hb=height[b]!;
     if((ha<level)===(hb<level)||ha===hb)continue;
     const x=Math.min(a,b),y=Math.max(a,b),key=`${x}/${y}`;let id=sampleKeys.get(key);
     if(id===undefined){id=samples.length;sampleKeys.set(key,id);samples.push({a:x,b:y,t:(level-height[x]!)/(height[y]!-height[x]!)});}hits.push(id);
    }
    if(hits.length===2&&hits[0]!==hits[1])segments.push([hits[0]!,hits[1]!,f]);
   }yield;
  }
  // perf-impl-187 BOUNDARY-LINE JOINS. Separately meshed sheets that meet
  // along a shared line with non-matching vertices (a T-junction: the d8fc
  // building's 135 flat panels) have no common vertex, so the weld above
  // cannot join them and every section stopped at each panel's free edge.
  // The same surface point is the same section point: a sample on a welded
  // BOUNDARY edge (one face) of one face component that coincides with a
  // sample on a PARALLEL boundary edge of another component is one sample.
  // It is source-space equality on coincident boundary lines at an intrinsic
  // level, not camera proximity, a centre test or a chord. A sample with more
  // than one such partner joins none, interior edges never join.
  const alias=yield* boundaryLineJoins(samples,triangles,edges,faceRoot,point,lineTolerance);
  for(const segment of segments){segment[0]=alias[segment[0]]!;segment[1]=alias[segment[1]]!;}
  const absorbed=new Map<number,number[]>();for(let id=0;id<alias.length;id++)if(alias[id]!==id){const list=absorbed.get(alias[id]!);if(list)list.push(id);else absorbed.set(alias[id]!,[id]);}
  for(let id=segments.length-1;id>=0;id--)if(segments[id]![0]===segments[id]![1])segments.splice(id,1);
  for(const [id,segment]of segments.entries())for(const hit of segment.slice(0,2)){const list=incidence.get(hit)??[];list.push(id);incidence.set(hit,list);}
  const seen=new Set<number>(),current:PartSection[]=[];
  for(let first=0;first<segments.length;first++){
   if(seen.has(first))continue;
   const pending=[first],members:number[]=[],vertices=new Set<number>();seen.add(first);
   while(pending.length){const at=pending.pop()!,segment=segments[at]!;members.push(at);for(const v of segment.slice(0,2)){vertices.add(v);for(const next of incidence.get(v)??[])if(!seen.has(next)){seen.add(next);pending.push(next);}}yield;}
   const closed=[...vertices].every(v=>incidence.get(v)!.length===2),order:number[]=[];
   if(closed){let at=segments[first]![0],before=-1;do{order.push(at);const next=incidence.get(at)!.find(e=>e!==before)!;const edge=segments[next]!;at=edge[0]===at?edge[1]:edge[0];before=next;}while(at!==order[0]&&order.length<=vertices.size);}
   else order.push(...vertices);
   const local=new Map(order.map((v,i)=>[v,i])),lineage=[...new Set(members.map(i=>segments[i]![2]))].sort((a,b)=>a-b),center=[0,0,0];let total=0;
   for(const i of members){const s=segments[i]!,a=partPoint(mesh,samples[s[0]]!),b=partPoint(mesh,samples[s[1]]!),w=length(sub(a,b));total+=w;for(let k=0;k<3;k++)center[k]!+=(a[k]!+b[k]!)*w/2;}
   const aliases=order.flatMap((v,i)=>(absorbed.get(v)??[]).map(id=>{const sample=samples[id]!;return {sample:i,a:sample.a,b:sample.b,t:sample.t,face:edges.get(`${sample.a}/${sample.b}`)?.faces[0]??-1};}));
   const section:PartSection={id:sections.length,component:faceRoot(lineage[0]!),level,samples:order.map(v=>samples[v]!),segments:members.map(i=>{const s=segments[i]!;return [local.get(s[0])!,local.get(s[1])!,s[2]] as const;}),faces:lineage,closed,center:center.map(v=>v/(total||1)) as unknown as Point,...(aliases.length?{aliases}:{})};
   sections.push(section);sectionStation.push(station);current.push(section);yield;
  }
  // Preserve annular/through-hole boundaries. Nesting classifies sections,
  // not source components as extra solid limbs.
  const chart=(s:PartSection)=>s.samples.map(p=>{const q=partPoint(mesh,p);return [dot(q,basis),dot(q,vertical)] as const;});
  const polygons=new Map(current.filter(s=>s.closed).map(s=>[s.id,chart(s)]));
  const contains=(poly:readonly (readonly [number,number])[],q:readonly [number,number])=>{let yes=false;for(let i=0,j=poly.length-1;i<poly.length;j=i++){const a=poly[i]!,b=poly[j]!;if((a[1]>q[1])!==(b[1]>q[1])&&q[0]<(b[0]-a[0])*(q[1]-a[1])/(b[1]-a[1])+a[0])yes=!yes;}return yes;};
  const area=(poly:readonly (readonly [number,number])[])=>Math.abs(poly.reduce((sum,p,i)=>{const q=poly[(i+1)%poly.length]!;return sum+p[0]*q[1]-q[0]*p[1];},0));
  for(let i=0;i<current.length;i++){const s=current[i]!,poly=polygons.get(s.id);if(poly?.length){const outer=current.filter(t=>t!==s&&t.component===s.component&&polygons.has(t.id)&&contains(polygons.get(t.id)!,poly[0]!)).sort((a,b)=>area(polygons.get(a.id)!)-area(polygons.get(b.id)!))[0];if(outer){const nested={...s,inside:outer.id};sections[s.id]=nested;current[i]=nested;}}yield;}
  stations.push(current);
 }
 const bands:PartBand[]=[];
 const edgeList=[...edges.values()],edgeLow=new Float64Array(edgeList.length),edgeHigh=new Float64Array(edgeList.length);
 for(const [i,edge]of edgeList.entries()){edgeLow[i]=Math.min(height[edge.a]!,height[edge.b]!);edgeHigh[i]=Math.max(height[edge.a]!,height[edge.b]!);yield;}
 const slabFaces=faceSpans(),slabEdges=spanIndex(edgeLow,edgeHigh)();
 const slabParent=new Int32Array(faceCount).fill(-1);let previousFaces:readonly number[]=[];
 // Each slab connects sections by ORIGINAL surface incidence. A projected
 // crossing or two nearby section centres cannot manufacture a fork.
 for(let station=0;station+1<stations.length;station++){
  const lower=stations[station]!,upper=stations[station+1]!,lo=lower[0]?.level,hi=upper[0]?.level;if(lo===undefined||hi===undefined)continue;
  const activeFaces=yield* slabFaces(lo,hi);
  for(const f of previousFaces)slabParent[f]=-1;
  for(const f of activeFaces)slabParent[f]=f;
  previousFaces=activeFaces;
  const root=(f:number):number=>{let r=f;while(slabParent[r]!==r)r=slabParent[r]!;while(slabParent[f]!==f){const n=slabParent[f]!;slabParent[f]=r;f=n;}return r;};
  for(const index of yield* slabEdges(lo,hi)){
   const edge=edgeList[index]!;
   if(Math.max(height[edge.a]!,height[edge.b]!)>lo&&Math.min(height[edge.a]!,height[edge.b]!)<hi){const active=edge.faces.filter(f=>slabParent[f]!>=0);for(let i=1;i<active.length;i++){const a=root(active[0]!),b=root(active[i]!);slabParent[Math.max(a,b)]=Math.min(a,b);}}yield;
  }
  const groups=new Map<number,{lower:Set<number>;upper:Set<number>;faces:number[];vertices:Set<number>}>();
  for(const f of activeFaces){if(slabParent[f]!>=0){const id=root(f),group=groups.get(id)??{lower:new Set(),upper:new Set(),faces:[],vertices:new Set()};group.faces.push(f);for(const v of triangles[f]!)if(critical.has(height[v]!)&&height[v]!>lo&&height[v]!<hi)group.vertices.add(v);groups.set(id,group);}yield;}
  for(const [side,list]of [['lower',lower],['upper',upper]] as const)for(const s of list)for(const f of s.faces)if(slabParent[f]!>=0)groups.get(root(f))![side].add(s.id);
  for(const group of groups.values()){if(group.lower.size||group.upper.size)bands.push({id:bands.length,lower:[...group.lower],upper:[...group.upper],faces:group.faces,criticalVertices:[...group.vertices].sort((a,b)=>a-b)});yield;}
 }
 // Part labels: which chains of sections are limbs, where they fork, and which
 // free ends are roots or caps. Decided once from the section graph and rest
 // geometry; no camera, name or glyph takes part.
 const above:number[][]=sections.map(()=>[]),below:number[][]=sections.map(()=>[]);
 for(const band of bands){for(const s of band.lower)above[s]!.push(band.id);for(const s of band.upper)below[s]!.push(band.id);}
 const degree=(band:PartBand)=>band.lower.length+band.upper.length;
 const chainParent=Uint32Array.from({length:sections.length},(_,i)=>i);
 const chainRoot=(s:number):number=>{let r=s;while(chainParent[r]!==r)r=chainParent[r]!;while(chainParent[s]!==s){const n=chainParent[s]!;chainParent[s]=r;s=n;}return r;};
 for(const band of bands)if(band.lower.length===1&&band.upper.length===1){const a=chainRoot(band.lower[0]!),b=chainRoot(band.upper[0]!);chainParent[Math.max(a,b)]=Math.min(a,b);}
 // The support plane is the lowest source Y, the up the support test reads.
 let floor=Infinity,ceiling=-Infinity;for(const v of used){floor=Math.min(floor,p[v*3+1]!);ceiling=Math.max(ceiling,p[v*3+1]!);}
 const support=floor+Math.max(1e-6,(ceiling-floor)*PART_ROOT_PLANE);
 const neighbors:number[][]=Array.from({length:faceCount},()=>[]);
 for(const edge of edgeList){for(const a of edge.faces)for(const b of edge.faces)if(a!==b)neighbors[a]!.push(b);yield;}
 // A free end owns the surface beyond its section: the faces wholly on that
 // side that connect to it (the tip of a branch, the foot of a trunk).
 const reachesSupport=function*(section:PartSection,side:-1|1):Generator<void,boolean>{
  const seen=new Set(section.faces),pending=[...section.faces];
  while(pending.length){
   const face=pending.pop()!;
   // Only corners on this end's side of the section count: a short post's
   // one section spans both of its ends.
   for(let k=0;k<3;k++){const v=ix[face*3+k]!,h=height[representatives[v]!]!;if((side<0?h<=section.level:h>=section.level)&&p[v*3+1]!<=support)return true;}
   for(const next of neighbors[face]!)if(!seen.has(next)&&(side<0?faceHigh[next]!<=section.level:faceLow[next]!>=section.level)){seen.add(next);pending.push(next);}
   yield;
  }
  return false;
 };
 const ends=new Uint8Array(sections.length),bandEnds=new Uint8Array(bands.length);
 for(const section of sections){
  for(const [side,list]of [[-1,below[section.id]!],[1,above[section.id]!]] as const){
   if(!list.every(id=>degree(bands[id]!)===1))continue;
   const label=(yield* reachesSupport(section,side))?PART_ROOT:PART_CAP;ends[section.id]!|=label;for(const id of list)bandEnds[id]!|=label;
  }
 }
 const members=new Map<number,number[]>();for(const section of sections){const key=chainRoot(section.id),list=members.get(key);if(list)list.push(section.id);else members.set(key,[section.id]);}
 const chainOf=new Int32Array(sections.length).fill(-1),chains:PartChain[]=[];
 for(const list of members.values()){
  const id=chains.length,ordered=[...list].sort((a,b)=>sections[a]!.level-sections[b]!.level||a-b);let axial=0,path=0,width=0,tube=true,endBits=0;
  for(const [i,s]of ordered.entries()){
   const section=sections[s]!,station=sectionStation[s]!;chainOf[s]=id;endBits|=ends[s]!;
   axial+=levels[station+1]!-levels[station]!;if(i)path+=length(sub(section.center,sections[ordered[i-1]!]!.center));
   tube&&=section.closed&&section.inside===undefined;
   let radius=0;for(const sample of section.samples)radius+=length(sub(partPoint(mesh,sample),section.center));width+=section.samples.length?2*radius/section.samples.length:0;
   yield;
  }
  width/=ordered.length;const extent=Math.max(axial,path),limb=tube&&width>0&&extent>=PART_LIMB_ELONGATION*width;
  chains.push({id,sections:ordered,bands:[],labels:(limb?PART_LIMB:0)|endBits,length:extent,width});
 }
 const chainWord=(chain:number)=>(((chain+1)<<PART_CHAIN_SHIFT)|(chains[chain]!.labels&PART_LIMB))>>>0;
 for(const section of sections)sections[section.id]={...section,labels:(chainWord(chainOf[section.id]!)|ends[section.id]!)>>>0};
 for(const band of bands){
  // A fork belongs to no single chain; a link or a tip belongs to the chain
  // of its one section.
  const owner=degree(band)>=3?-1:band.lower.length===1&&band.upper.length<=1?chainOf[band.lower[0]!]!:band.upper.length===1&&!band.lower.length?chainOf[band.upper[0]!]!:-1;
  if(owner>=0)(chains[owner]!.bands as number[]).push(band.id);
  bands[band.id]={...band,labels:((degree(band)>=3?PART_FORK:0)|(owner>=0?chainWord(owner):0)|bandEnds[band.id]!)>>>0};
 }
 // Free-end cap regions: a section side with no band (no slab beyond it).
 const caps:PartCap[]=[];
 for(const section of sections){
  for(const [side,list]of [[-1,below[section.id]!],[1,above[section.id]!]] as const){
   if(list.length)continue;
   const seen=new Set(section.faces),pending=[...section.faces];
   while(pending.length){
    const face=pending.pop()!;
    for(const next of neighbors[face]!)if(!seen.has(next)&&(side<0?faceHigh[next]!<=section.level:faceLow[next]!>=section.level)){seen.add(next);pending.push(next);}
    yield;
   }
   caps.push({id:caps.length,section:section.id,side,faces:[...seen].sort((a,b)=>a-b)});
  }
 }
 return {axis,origin,sections,bands,levels,vertexRepresentatives:representatives,chains,caps,heights:height};
}

/** A2 residency: each engine mesh's part graph compiled ONCE per `sourceGeometry` (its rest
 * positions and indices) in a worker (this module), then read every frame through the
 * native field: `heights` is the per-corner height table the corner replay interpolates into the
 * face field; `labels` holds, from word PART_SOURCES on, two words per source face (its band's
 * word, a cap face its section's word | PART_CAP; its smooth patch), word k the first of source k. The
 * field's domain for source k is PART_DOMAIN | k. Heightfields and liquids get the edge network only. One table
 * per device. */
export const PART_SOURCES=4096,PART_DOMAIN=0x10000000;
type Geometry={readonly positions:Float32Array;readonly indices:Uint32Array;readonly surface?:string;readonly construction?:SourceConstruction};
/** The worker's compile of one source, its label block: [faces F, 0, 0, A6 class (1 round)], per face
 * [part word, smooth patch] (2F); then the feature network: J junctions, per face corner its junction + 1 (3F, when J > 0), per
 * junction [paths, then up to 6 path ends as junction + 1, 0] (8J); and the per-corner heights.
 * A smooth patch is the faces joined across welded edges whose dihedral turn is under 40 degrees;
 * D10 draws a crease only between two patches (a facet edge inside one patch is no crease). */
/** Compile affine coordinates once. Four original native vertex results carry each rigid
 * feature through perspective, instancing and the exact wheel/part pose on the GPU. */
function rigidFeaturePaths(features:RigidSourceFeatures|undefined){
 const paths=(features?.paths??[]).map(path=>({...path,paper:false}));
 for(const opening of features?.openings??[]){
  const points=[...opening.points];if(points[0]!.some((n,k)=>n!==points.at(-1)![k]))points.push(points[0]!);
  paths.push({id:'\u0000opening\u0000'+opening.id,points,rank:4,paper:true});
 }
 return paths;
}
export function rigidFeatureWords(positions:Float32Array,indices:Uint32Array,features:RigidSourceFeatures|undefined,rep:Uint32Array,junctions:number[],index:Map<number,number>,ends:number[]):Uint32Array{
 if(!features||(!features.paths.length&&!features.tone?.length&&!features.openings?.length))return Uint32Array.of(0);
 const at=(v:number)=>[positions[3*v]!,positions[3*v+1]!,positions[3*v+2]!];
 const sub=(a:number[],b:number[])=>a.map((x,k)=>x-b[k]!);
 const cross=(a:number[],b:number[])=>[a[1]!*b[2]!-a[2]!*b[1]!,a[2]!*b[0]!-a[0]!*b[2]!,a[0]!*b[1]!-a[1]!*b[0]!];
 const scalar=(a:number[],b:number[])=>a.reduce((s,x,k)=>s+x*b[k]!,0);
 const pool=[...new Set(Array.from(indices,v=>rep[v]!))];
 const pick=(score:(v:number)=>number)=>pool.reduce((best,v)=>score(v)>score(best)?v:best,pool[0]!);
 const a=pool[0]!,origin=at(a),b=pick(v=>scalar(sub(at(v),origin),sub(at(v),origin))),u=sub(at(b),origin);
 const c=pick(v=>{const n=cross(u,sub(at(v),origin));return scalar(n,n);}),v=sub(at(c),origin),normal=cross(u,v);
 const d=pick(v=>Math.abs(scalar(normal,sub(at(v),origin)))),w=sub(at(d),origin),det=scalar(u,cross(v,w));
 const scale=Math.sqrt(scalar(u,u));if(!Number.isFinite(scale)||scale===0||scalar(normal,normal)<scale**4*1e-12)throw Error('Rigid features require non-collinear original supports');
 const planar=Math.abs(det)<scale**3*1e-8,refs=[a,b,c,planar?a:d].map(vertex=>{
  let j=index.get(vertex);if(j===undefined){j=junctions.length;index.set(vertex,j);junctions.push(vertex);ends.push(...Array(8).fill(0));}return j+1;
 });
 const data:number[]=[];
 const sites=[...rigidFeaturePaths(features).flatMap(path=>path.points.map((point,k)=>({point,rank:k===0?-path.rank:path.rank}))),...(features.tone??[]).map(site=>({point:site.point,rank:site.level}))];
 for(const {point,rank}of sites){
  const p=sub([...point],origin);let x:number,y:number,z=0;
  if(planar){
   if(Math.abs(scalar(normal,p))>Math.sqrt(scalar(normal,normal))*scale*1e-5)throw Error('Rigid feature leaves its planar source');
   const uu=scalar(u,u),uv=scalar(u,v),vv=scalar(v,v),pu=scalar(p,u),pv=scalar(p,v),div=uu*vv-uv*uv;x=(pu*vv-pv*uv)/div;y=(pv*uu-pu*uv)/div;
  }else{x=scalar(p,cross(v,w))/det;y=scalar(u,cross(p,w))/det;z=scalar(u,cross(v,p))/det;}
  data.push(x,y,z,rank);
 }
 const words=new Uint32Array(5+data.length);words[0]=data.length/4;words.set(refs,1);new Float32Array(words.buffer,20).set(data);return words;
}
/** Compile uninterrupted source courses through explicitly shared ports.
 * A two-way join of equal-role/equal-rank paths is one construction, so a
 * source tile boundary cannot restart its native run. Branches and declared
 * role/rank changes keep their own courses. Every original site is retained,
 * including both addresses at a joint whose native deformation may differ. */
export function sourcePathCourses(paths:readonly SourcePathFeature[]):readonly SourcePathFeature[]{
 const ports=new Map<number,{path:SourcePathFeature;end:0|1}[]>();
 for(const path of paths)for(const end of [0,1] as const){const entries=ports.get(path.ports[end])??[];entries.push({path,end});ports.set(path.ports[end],entries);}
 const used=new Set<number>(),courses:SourcePathFeature[]=[];
 const next=(path:SourcePathFeature,end:0|1)=>{
  const entries=ports.get(path.ports[end]);if(entries?.length!==2)return;
  const other=entries.find(entry=>entry.path!==path);if(!other||used.has(other.path.id)||other.path.rank!==path.rank||(other.path.geometryRole??'shoulder')!==(path.geometryRole??'shoulder'))return;
  return other;
 };
 for(const seed of paths){
  if(used.has(seed.id))continue;used.add(seed.id);const chain=[{path:seed,reverse:false}];
  for(;;){const first=chain[0]!,entry=next(first.path,first.reverse?1:0);if(!entry)break;used.add(entry.path.id);chain.unshift({path:entry.path,reverse:entry.end===0});}
  for(;;){const last=chain.at(-1)!,entry=next(last.path,last.reverse?0:1);if(!entry)break;used.add(entry.path.id);chain.push({path:entry.path,reverse:entry.end===1});}
  const first=chain[0]!,last=chain.at(-1)!;
  courses.push({...seed,id:Math.min(...chain.map(entry=>entry.path.id)),sites:chain.flatMap(({path,reverse})=>reverse?[...path.sites].reverse():path.sites),
   ports:[first.path.ports[first.reverse?1:0],last.path.ports[last.reverse?0:1]],faces:chain.flatMap(entry=>entry.path.faces??[])});
 }
 return courses;
}
/** Original vertex/face addresses retain the native material deformation.
 * A face site is the barycentric combination of its three native clips. */
export function sourcePathWords(indices:Uint32Array,construction:SourceConstruction|undefined,junctions:number[],index:Map<number,number>,ends:number[]):Uint32Array{
 const paths=sourcePathCourses(construction?.paths??[]);if(!paths.length)return Uint32Array.of(0);
 const joint=(v:number)=>{let j=index.get(v);if(j===undefined){j=junctions.length;index.set(v,j);junctions.push(v);ends.push(...Array(8).fill(0));}return j+1;};
 const points=paths.flatMap(path=>path.sites.map((site,k)=>({site,rank:(k===0?-1:1)*(path.rank===0?4:2)})));
 const words=new Uint32Array(1+8*points.length),floats=new Float32Array(words.buffer);words[0]=points.length;
 points.forEach(({site,rank},i)=>{const at=1+i*8;
  if(site.kind==='vertex'){const j=joint(site.vertex);words.set([j,j,j],at);floats.set([rank,1,0,0],at+3);}
  else{words.set([0,1,2].map(k=>joint(indices[3*site.face+k]!)),at);floats.set([rank,...site.barycentric],at+3);}
 });return words;
}
/** Immutable path records keep native IDs, ports and point intervals through
 * GPU playback; no visible-fragment enumeration defines correspondence. */
function featureRecords(construction:SourceConstruction|undefined):Uint32Array{
 const records:number[]=[];let start=0;const ports=new Map<string,number>();
 const port=(point:readonly number[])=>{const key=point.join(',');let id=ports.get(key);if(id===undefined){id=ports.size;ports.set(key,id);}return id;};
 const hash=(id:string)=>{let h=2166136261;for(const c of id)h=Math.imul(h^c.charCodeAt(0),16777619);return h>>>0;};
 for(const path of rigidFeaturePaths(construction?.rigidFeatures)){records.push(start,path.points.length,hash(path.id),port(path.points[0]!),port(path.points.at(-1)!),SOURCE_GEOMETRY_ROLES.indexOf(path.geometryRole??'shoulder'),+path.paper,0);start+=path.points.length;}
 const tone=construction?.rigidFeatures?.tone??[],toneStart=start;start+=tone.length;
 for(const path of sourcePathCourses(construction?.paths??[])){records.push(start,path.sites.length,path.id,path.ports[0],path.ports[1],SOURCE_GEOMETRY_ROLES.indexOf(path.geometryRole??'shoulder'),0,0);start+=path.sites.length;}
 return Uint32Array.of(records.length/8,...records,tone.length,...tone.flatMap((site,i)=>[toneStart+i,site.level]));
}
export function partFaceWords(positions:Float32Array,indices:Uint32Array,surface?:string,construction?:SourceConstruction){
 if(construction)validateSourceConstruction(construction,indices.length,positions.length/3);
 // A heightfield or liquid surface has no limbs or caps: only its smooth patches.
 const graph=surface?undefined:(()=>{const work=meshPartWork({positions,indices});let step=work.next();while(!step.done)step=work.next();return step.value;})();
 const faces=indices.length/3,rep=graph?.vertexRepresentatives??Uint32Array.from({length:positions.length/3},(_,v)=>v),word=new Uint32Array(2*faces);
 const normal=new Float64Array(3*faces),root=Uint32Array.from({length:faces},(_,f)=>f),ids=new Map<number,number>(),edge:number[]=[],twin:number[]=[];
 const find=(f:number):number=>{while(root[f]!==f)f=root[f]=root[root[f]!]!;return f;};
 for(let f=0;f<faces;f++){
  const [a,b,c]=[0,1,2].map(k=>indices[3*f+k]!*3),u=[0,1,2].map(i=>positions[b!+i]!-positions[a!+i]!),v=[0,1,2].map(i=>positions[c!+i]!-positions[a!+i]!);
  const n=[u[1]!*v[2]!-u[2]!*v[1]!,u[2]!*v[0]!-u[0]!*v[2]!,u[0]!*v[1]!-u[1]!*v[0]!],l=Math.hypot(...n)||1;normal.set(n.map(x=>x/l),3*f);
  for(let k=0;k<3;k++){
   const p=rep[indices[3*f+k]!]!,q=rep[indices[3*f+(k+1)%3]!]!,key=Math.min(p,q)*2**26+Math.max(p,q);let e=ids.get(key);
   if(e===undefined){ids.set(key,edge.length);edge.push(f);}
   else{twin[e]=f; // a degenerate face (a sphere's pole sliver, zero normal) turns no angle: it joins its neighbour
    const g=edge[e]!,d=normal[3*f]!*normal[3*g]!+normal[3*f+1]!*normal[3*g+1]!+normal[3*f+2]!*normal[3*g+2]!;
    if(d>.766||!normal[3*f]&&!normal[3*f+1]&&!normal[3*f+2]||!normal[3*g]&&!normal[3*g+1]&&!normal[3*g+2])root[find(f)]=find(g);}
  }
 }
 let patches=0;for(let f=0;f<faces;f++){word[2*f+1]=find(f);if(root[f]===f)patches++;}
 // An end bit marks a free end's own region only: the lower end of a section that reaches the support plane is the root.
 for(const band of graph?.bands??[])for(const f of band.faces)word[2*f]=(band.labels??0)&~(PART_ROOT|PART_CAP);
 for(const cap of graph?.caps??[]){const l=graph!.sections[cap.section]!.labels??0,end=l&PART_ROOT&&cap.side<0?PART_ROOT:PART_CAP;for(const f of cap.faces)word[2*f]=(l&~(PART_ROOT|PART_CAP)|end)>>>0;}
 // A6 class: a round is one smooth patch, no limb, about as deep as wide and tall at rest (a ball, a head).
 const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
 for(let k=0;k<positions.length;k++){lo[k%3]=Math.min(lo[k%3]!,positions[k]!);hi[k%3]=Math.max(hi[k%3]!,positions[k]!);}
 const size=hi.map((h,i)=>h-lo[i]!);
 const limbed=(graph?.chains??[]).some(c=>c.labels&PART_LIMB),round=!!graph&&patches===1&&!limbed&&Math.min(...size)>=.75*Math.max(...size);
 // A thin round's outer envelope remains round despite cap seams, spokes or
 // a hub. Recognize the source's complete radial support, not its name or
 // one current view. Rectangles and crosses leave empty/short sectors.
 const thin=size.indexOf(Math.min(...size)),radial=[0,1,2].filter(axis=>axis!==thin),radii=radial.map(axis=>size[axis]!/2);
 let disc=false;
 if(radii[0]!>0&&Math.min(...radii)*2>size[thin]!*2&&Math.max(...radii)<1.1*Math.min(...radii)){
  const radius=(radii[0]!+radii[1]!)/2,sectors=new Float64Array(8);
  for(let v=0;v<positions.length/3;v++){
   const x=positions[3*v+radial[0]!]!-(lo[radial[0]!]!+hi[radial[0]!]!)/2,y=positions[3*v+radial[1]!]!-(lo[radial[1]!]!+hi[radial[1]!]!)/2;
   const sector=Math.min(7,Math.floor((Math.atan2(y,x)+Math.PI)*4/Math.PI));sectors[sector]=Math.max(sectors[sector]!,Math.hypot(x,y));
  }
  disc=[...sectors].every(r=>r>=.85*radius&&r<=1.15*radius);
 }
 // A2 plane regions with shared edges (agreed design, Selection): the FEATURE NETWORK. A feature edge is a welded edge between two
 // smooth patches, or of one face only (a border). A junction is a vertex where feature edges meet and turn (not the middle of a
 // straight edge); a path joins two junctions along feature edges that run straight (each turn under 10 degrees).
 const owned=new Uint8Array(faces);for(const path of construction?.paths??[])for(const [first,count]of path.faces??[])owned.fill(1,first,first+count);
 const near=new Map<number,number[]>(),at=(v:number)=>[0,1,2].map(k=>positions[3*v+k]!);
 if(graph)for(const [key,e]of ids)if((twin[e]===undefined||find(edge[e]!)!==find(twin[e]!))&&!(owned[edge[e]!]&&(twin[e]===undefined||owned[twin[e]!]))){
  const p=Math.floor(key/2**26),q=key-p*2**26;if(p===q)continue;
  for(const [v,o]of [[p,q],[q,p]]){const list=near.get(v!);if(list)list.push(o!);else near.set(v!,[o!]);}
 }
 const through=(v:number)=>{
  const n=near.get(v)!;if(n.length!==2)return false;
  const [a,b]=n.map(o=>at(o).map((x,k)=>x-at(v)[k]!)),l=Math.hypot(...a!)*Math.hypot(...b!);return l>0&&dot(a!,b!)<-.985*l;
 };
 const junctions=[...near.keys()].filter(v=>!through(v)),index=new Map(junctions.map((v,j)=>[v,j])),ends:number[]=[];
 for(const v of junctions){
  const out:number[]=[];
  for(const first of near.get(v)!){
   let prev=v,cur=first;for(let guard=0;guard<4096&&!index.has(cur);guard++){const next=near.get(cur)?.find(o=>o!==prev);if(next===undefined)break;prev=cur;cur=next;}
   if(index.has(cur)&&cur!==v&&out.length<6)out.push(index.get(cur)!+1);
  }
  ends.push(out.length,...out,...Array(7-out.length).fill(0));
 }
 const features=rigidFeatureWords(positions,indices,construction?.rigidFeatures,rep,junctions,index,ends);
 const attached=sourcePathWords(indices,construction,junctions,index,ends),records=featureRecords(construction);
 const J=junctions.length<65536?junctions.length:0;
 // Header: faces, smooth patches, liquid, then bit 0 round and bit 1 limbed (the source has limb chains: fingers, posts).
 const labels=new Uint32Array(5+word.length+(J?3*faces+8*J:0)+features.length+attached.length+records.length);labels.set([faces,patches,+(surface==='liquid'),+round|+limbed<<1|+disc<<2]);labels.set(word,4);
 labels[4+2*faces]=J;
 if(J){for(let c=0;c<3*faces;c++)labels[5+2*faces+c]=(index.get(rep[indices[c]!]!)??-1)+1;labels.set(ends,5+5*faces);}
 labels.set(features,5+word.length+(J?3*faces+8*J:0));
 labels.set(attached,5+word.length+(J?3*faces+8*J:0)+features.length);
 labels.set(records,5+word.length+(J?3*faces+8*J:0)+features.length+attached.length);
 return {labels,heights:Float32Array.from(indices,v=>graph?.heights?.[rep[v]!]??0),junctions:Uint32Array.from(rep,(r,v)=>J?(index.get(v)??index.get(r)??-1)+1:0)};
}
// This module is also its own worker: in a worker scope it compiles each posted source off the frame thread.
if(typeof WorkerGlobalScope!=='undefined'&&self instanceof WorkerGlobalScope)self.onmessage=({data:{id,positions,indices,surface,construction}}:MessageEvent)=>{
 const {labels,heights,junctions}=partFaceWords(positions,indices,surface,construction);self.postMessage({id,labels,heights,junctions},{transfer:[labels.buffer,heights.buffer,junctions.buffer]});
};
type Source={domain:number;heights:GPUBuffer;corners:number;junctions:GPUBuffer};
const perDevice=new WeakMap<GPUDevice,PartSources>();
const NO_FEATURE_SITES=new Float32Array(0);
export class PartSources {
 static of(device:GPUDevice):PartSources{let s=perDevice.get(device);if(!s){s=new PartSources(device);perDevice.set(device,s);}return s;}
 /** Keyed by the rest positions array: a host may wrap the same arrays in a new record each frame. */
 private readonly sources=new WeakMap<Float32Array,Source|null>();
 private count=0;private used=PART_SOURCES;private labels:GPUBuffer;
 private publishedRevision=0;
 /** Changes whenever a compiled source or authored world-path block becomes usable. */
 get revision():number{return this.publishedRevision;}
 private rigid=false;
 get hasRigidFeatures():boolean{return this.rigid;}
 private paper=false;
 get hasProtectedPaper():boolean{return this.paper;}
 private worker?:Worker;private readonly ready:(()=>void)[]=[];private readonly waiting=new Map<number,(compiled:{labels:Uint32Array;heights:Float32Array;junctions:Uint32Array})=>void>();
 /** Sources whose compile has not returned: the frame is still being prepared. */
 get compiling():number{return this.waiting.size;}
 /** Publish completed worker output together before cameras capture this
  * frame. A long-running neighbour must not hide an already compiled mesh. */
 publishReady():void{if(this.ready.length)for(const publish of this.ready.splice(0))publish();}

 /** The label table as B4 binds it (bound per frame: the table grows). */
 binding():GPUBufferBinding{return {buffer:this.labels};}
 private constructor(private readonly device:GPUDevice){this.labels=this.table(1<<20);}
 private table(words:number){return this.device.createBuffer({label:'MAIN A2 part labels',size:words*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});}
 source(geometry:Geometry|undefined):Source|undefined{
  if(!geometry)return undefined;
  if(geometry.construction?.rigidFeatures?.openings?.length)this.paper=true;
  if(geometry.construction?.rigidFeatures?.paths.length||geometry.construction?.rigidFeatures?.tone?.length||geometry.construction?.rigidFeatures?.openings?.length||geometry.construction?.paths?.length)this.rigid=true;
  if(!this.sources.has(geometry.positions)){this.sources.set(geometry.positions,null);if(this.count+1<PART_SOURCES)this.compile(geometry);}
  return this.sources.get(geometry.positions)??undefined;
 }
 /** Authored world paths: original [x,y,z,rank] points followed by their
  * immutable [start,end,geometryRole,0] records and bounded tone sites. Returns the number
  * of complete construction tasks, not discarded point tasks. */
 private drawn?:Float32Array;private drawnTones?:Float32Array;private drawnRoles?:Uint32Array;private drawnPaths=0;
 lines(points?:Float32Array,tones?:Float32Array,roles?:Uint32Array):number{
  points??=NO_FEATURE_SITES;tones??=NO_FEATURE_SITES;
  if(points!==this.drawn||tones!==this.drawnTones||roles!==this.drawnRoles){
   const starts:number[]=[];for(let i=0;i<points.length/4;i++)if(points[4*i+3]!<0)starts.push(i);
   if(roles&&(roles.length!==starts.length||roles.some(role=>role>3)))throw Error('World feature roles must match the original paths');
   const records=starts.flatMap((start,i)=>[start,starts[i+1]??points.length/4,roles?.[i]??1,0]);
   const block=new Uint32Array(3+points.length+records.length+tones.length);block[0]=points.length/4;block.set(new Uint32Array(points.buffer,points.byteOffset,points.length),1);
   block[1+points.length]=starts.length;block.set(records,2+points.length);
   const toneAt=2+points.length+records.length;block[toneAt]=tones.length/4;block.set(new Uint32Array(tones.buffer,tones.byteOffset,tones.length),toneAt+1);
   this.drawn=points;this.drawnTones=tones;this.drawnRoles=roles;this.drawnPaths=Math.max(starts.length,tones.length/4);this.append(0,block);this.publishedRevision++;
  }
  return this.drawnPaths;
 }
 private append(id:number,labels:Uint32Array){
  if(this.used+labels.length>this.labels.size/4){ // grow
   const old=this.labels,e=this.device.createCommandEncoder();this.labels=this.table(2**Math.ceil(Math.log2(this.used+labels.length)));
   e.copyBufferToBuffer(old,0,this.labels,0,old.size);this.device.queue.submit([e.finish()]);old.destroy();
  }
  this.device.queue.writeBuffer(this.labels,id*4,Uint32Array.of(this.used));this.device.queue.writeBuffer(this.labels,this.used*4,labels);this.used+=labels.length;
 }
 private compile(g:Geometry){
  this.worker??=Object.assign(new Worker(new URL('./mesh-part-graph.ts',import.meta.url),{type:'module'}),
   {onmessage:({data}:MessageEvent)=>{
    const apply=this.waiting.get(data.id);this.waiting.delete(data.id);if(apply)this.ready.push(()=>apply(data));
    if(!this.waiting.size||this.ready.length>=256)this.publishReady();
   }});
  const id=++this.count;
  this.waiting.set(id,({labels,heights,junctions})=>{
   this.append(id,labels);
   const buffer=this.device.createBuffer({label:'MAIN A2 corner heights',size:Math.max(16,heights.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
   this.device.queue.writeBuffer(buffer,0,heights);
   const vertices=this.device.createBuffer({label:'MAIN A2 original vertex junctions',size:Math.max(16,junctions.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
   this.device.queue.writeBuffer(vertices,0,junctions);
   this.sources.set(g.positions,{domain:PART_DOMAIN|id,heights:buffer,corners:g.indices.length,junctions:vertices});this.publishedRevision++;
  });
  this.worker.postMessage({id,positions:g.positions.slice(),indices:g.indices.slice(),surface:g.surface,construction:g.construction});
 }
}
