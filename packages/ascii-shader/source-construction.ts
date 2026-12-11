/** Authored part/assembly input, not a classification inferred from mesh names,
 * colour or the current camera. Glyph construction remains a separate consumer.
 * A primitive range names the ORIGINAL index stream of one immutable revision. */
export const SOURCE_CONSTRUCTION_SCHEMA='shallot.source-construction.v1' as const;
export const SOURCE_PART_ROLES=['blade','stem','head','trunk','crown','solid'] as const;
export type SourcePartRole=typeof SOURCE_PART_ROLES[number];
/** Addresses in the immutable ORIGINAL source, never current screen samples. */
export type SourcePathSite=
 | {readonly kind:'vertex';readonly vertex:number}
 | {readonly kind:'face';readonly face:number;readonly barycentric:readonly [number,number,number]};
export const SOURCE_GEOMETRY_ROLES=['rim_cap','shoulder','flank','return_base'] as const;
export type SourceGeometryRole=typeof SOURCE_GEOMETRY_ROLES[number];
export interface SourcePathFeature {
 readonly geometryRole?:SourceGeometryRole;
 readonly id:number;
 readonly sites:readonly SourcePathSite[];
 /** Stable start/end ports. Shared port IDs explicitly declare a join. */
 readonly ports:readonly [number,number];
 readonly rank:number;
 /** Optional ORIGINAL faces this path's construction owns, as [firstFace,
  * count] ranges (perf-impl-191). Only these faces' fine mesh edges may be
  * replaced by the path; every unlisted face keeps its full incumbent. Ranges
  * of all paths must be disjoint. Absent = the path adds a stroke but replaces
  * nothing. */
 readonly faces?:readonly (readonly [number,number])[];
}
export interface SourcePathPair {
 readonly id:number;
 readonly paths:readonly [number,number];
 /** Each row joins one endpoint of path A to its corresponding endpoint of B.
  * Reversing B is explicit; source iteration order does not decide the pairing. */
 readonly endPorts:readonly [readonly [number,number],readonly [number,number]];
 /** Source-attached protected gap polygon, closed implicitly. */
 readonly gap:readonly SourcePathSite[];
}
/** Explicitly rigid local features. They use the material's native pose, never an ECS guess.
 * Deforming sources retain vertex/face sites instead of declaring this contract. */
export interface RigidSourceFeatures {
 readonly paths:readonly {readonly id:string;readonly points:readonly (readonly [number,number,number])[];readonly rank:number;readonly role?:string;readonly geometryRole?:SourceGeometryRole;readonly references?:readonly number[]}[];
 readonly openings?:readonly {readonly id:string;readonly points:readonly (readonly [number,number,number])[]}[];
 readonly tone?:readonly {readonly id:string;readonly point:readonly [number,number,number];readonly level:number}[];
}
export interface SourceConstruction {
 readonly schema:typeof SOURCE_CONSTRUCTION_SCHEMA;
 readonly role:SourcePartRole;
 readonly components:readonly {
  readonly primitive:'box';
  readonly center:readonly [number,number,number];
  readonly size:readonly [number,number,number];
  readonly firstIndex:number;
  readonly indexCount:number;
 }[];
 readonly rigidFeatures?:RigidSourceFeatures;
 readonly paths?:readonly SourcePathFeature[];
 readonly pathPairs?:readonly SourcePathPair[];
}
const sourceId=(value:number)=>Number.isSafeInteger(value)&&value>=0&&value<=0xffffffff;
function validatePathSite(site:SourcePathSite,indexCount:number,vertexCount:number):void{
 if(site.kind==='vertex'){
  if(!sourceId(site.vertex)||site.vertex>=vertexCount)throw Error('Authored path vertex is outside the original source');
 }else if(site.kind==='face'){
  const weights=site.barycentric;
  if(!sourceId(site.face)||site.face>=indexCount/3||weights.length!==3||!weights.every(n=>Number.isFinite(n)&&n>=0&&n<=1)||Math.abs(weights[0]+weights[1]+weights[2]-1)>1e-6)
   throw Error('Invalid authored path face site');
 }else throw Error('Unsupported authored path site');
}
export function validateSourceConstruction(value:SourceConstruction,indexCount:number,vertexCount?:number):void{
 if(value.schema!==SOURCE_CONSTRUCTION_SCHEMA||!SOURCE_PART_ROLES.includes(value.role)||!Number.isSafeInteger(indexCount)||indexCount<0)
  throw Error('Invalid authored source construction');
 let end=0;
 for(const component of value.components){
  if(component.primitive!=='box'||component.center.length!==3||component.size.length!==3||!component.center.every(Number.isFinite)||
   !component.size.every(n=>Number.isFinite(n)&&n>0)||component.firstIndex!==end||!Number.isSafeInteger(component.indexCount)||component.indexCount<=0||component.indexCount%3)
   throw Error('Invalid authored construction component range');
  end+=component.indexCount;
 }
 // Path annotations may supplement arbitrary source geometry without
 // pretending it is a collection of boxes. Existing box coverage stays exact.
 if((value.components.length>0||(!value.paths?.length&&!value.rigidFeatures?.paths.length&&!value.rigidFeatures?.tone?.length&&!value.rigidFeatures?.openings?.length))&&end!==indexCount)throw Error('Authored construction does not cover original indices');
 if(value.rigidFeatures){
  const ids=new Set<string>();
  for(const path of value.rigidFeatures.paths){
   if(!path.id||ids.has(path.id)||path.points.length<2||!Number.isFinite(path.rank)||path.rank<=0||path.points.some(p=>p.length!==3||!p.every(Number.isFinite)))throw Error('Invalid rigid source feature');
   if(path.geometryRole!==undefined&&!SOURCE_GEOMETRY_ROLES.includes(path.geometryRole))throw Error('Invalid rigid source geometry role');
   ids.add(path.id);
  }
  const tones=new Set<string>();
  const openings=new Set<string>();
  for(const opening of value.rigidFeatures.openings??[]){
   if(!opening.id||openings.has(opening.id)||opening.points.length<3||new Set(opening.points.map(point=>point.join(','))).size<3||opening.points.some(point=>point.length!==3||!point.every(Number.isFinite)))throw Error('Invalid protected rigid opening');
   openings.add(opening.id);
  }
  for(const site of value.rigidFeatures.tone??[]){
   if(!site.id||tones.has(site.id)||site.point.length!==3||!site.point.every(Number.isFinite)||!Number.isInteger(site.level)||site.level<0||site.level>4)throw Error('Invalid bounded rigid source tone');
   tones.add(site.id);
  }
 }
 const paths=value.paths??[],pairs=value.pathPairs??[];
 if(paths.length||pairs.length){
  if(!Number.isSafeInteger(vertexCount)||vertexCount!<1||indexCount%3)throw Error('Authored paths require original source extents');
  const byId=new Map<number,SourcePathFeature>(),covered:[number,number][]=[];
  for(const path of paths){
   if(!sourceId(path.id)||byId.has(path.id)||path.sites.length<2||path.ports.length!==2||!path.ports.every(sourceId)||!Number.isFinite(path.rank)||path.rank<0)
    throw Error('Invalid authored path feature or identity');
   if(path.geometryRole!==undefined&&!SOURCE_GEOMETRY_ROLES.includes(path.geometryRole))throw Error('Invalid source geometry role');
   for(const site of path.sites)validatePathSite(site,indexCount,vertexCount!);
   for(const range of path.faces??[]){
    if(range.length!==2||!sourceId(range[0])||!Number.isSafeInteger(range[1])||range[1]<=0||range[0]+range[1]>indexCount/3)throw Error('Authored path face range is outside the original source');
    covered.push([range[0],range[1]]);
   }
   byId.set(path.id,path);
  }
  covered.sort((a,b)=>a[0]-b[0]);
  for(let k=1;k<covered.length;k++)if(covered[k]![0]<covered[k-1]![0]+covered[k-1]![1])throw Error('Authored path face ranges overlap');
  const pairIds=new Set<number>();
  for(const pair of pairs){
   if(!sourceId(pair.id)||pairIds.has(pair.id)||pair.paths.length!==2||pair.paths[0]===pair.paths[1]||pair.endPorts.length!==2||pair.endPorts.some(ports=>ports.length!==2))
    throw Error('Invalid authored path pair identity');
   const a=byId.get(pair.paths[0]),b=byId.get(pair.paths[1]);
   if(!a||!b)throw Error('Authored path pair references an absent feature');
   for(const [column,path]of [a,b].entries()){
    const actual=pair.endPorts.map(ports=>ports[column]);
    if(actual[0]===actual[1]||!path.ports.every(port=>actual.includes(port))||!actual.every(port=>path.ports.includes(port!)))
     throw Error('Authored path pair does not map both source endpoints');
   }
   if(pair.gap.length<3||new Set(pair.gap.map(site=>JSON.stringify(site))).size<3)throw Error('Authored path pair requires its protected source gap');
   for(const site of pair.gap)validatePathSite(site,indexCount,vertexCount!);
   pairIds.add(pair.id);
  }
 }
}
