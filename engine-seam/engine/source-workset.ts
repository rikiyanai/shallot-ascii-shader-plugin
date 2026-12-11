/** Native source broad phase. Rendering owns both its bounds and its change
 * stream; MAIN does not scan/reconstruct the World to guess what may show. */
import {Meshes,MeshInstance,type MeshHandle} from '../../core/mesh';
import {GlobalTransform} from '../../core/transform';
import {GlobalTransformHistory,globalTransformTable,isNativeGlobalTransformInterpolating,readNativeInterpolatedGlobalTransform} from '../../core/rendering/global-transform';
import {RenderContext} from '../../core/rendering/render';
import type {Resource,World} from '../../engine';
import {meshInstanceTable} from './preprocess';
import * as d from 'typegpu/data';
import {EntityMeshInstanceInput,MeshMaterial} from './material-data';
import {MaterialTypes} from './material-type';
import {SpatialIndex,type SpatialBounds} from './main-spatial-index';
import {resolvePosedBound,type PosedBoundAuthority} from './posed-bound-producer';
import {resolveGpuIndexedPosedBound} from './gpu-indexed-posed-bound';
const CULL_BOUNDS_OFFSET=d.memoryLayoutOf(EntityMeshInstanceInput,(row:any)=>row.cullBounds).offset;
/** Column-major world transform for one settled native pose.  This is the
 * same quaternion/scale convention used by posedBox and by the physical
 * source's GPU Root matrix; cache it with the pose, never rebuild it per
 * camera or per parent query. */
export function sourcePoseMatrix(p:Float32Array,out:Float32Array=new Float32Array(16)):Float32Array|undefined{
 if(p.length<12||![0,1,2,4,5,6,7,8,9,10].every(k=>Number.isFinite(p[k]!)))return;
 const x=p[4]!,y=p[5]!,z=p[6]!,w=p[7]!,sx=p[8]!,sy=p[9]!,sz=p[10]!;
 if(![sx,sy,sz].every(Number.isFinite))return;
 const xx=x*x,yy=y*y,zz=z*z,xy=x*y,xz=x*z,yz=y*z,wx=w*x,wy=w*y,wz=w*z;
 out.set([
  (1-2*(yy+zz))*sx, 2*(xy+wz)*sx, 2*(xz-wy)*sx, 0,
  2*(xy-wz)*sy, (1-2*(xx+zz))*sy, 2*(yz+wx)*sy, 0,
  2*(xz+wy)*sz, 2*(yz-wx)*sz, (1-2*(xx+yy))*sz, 0,
  p[0]!,p[1]!,p[2]!,1,
 ]);
 return out;
}
function posedBox(box:SpatialBounds,p:Float32Array):SpatialBounds|undefined{
 const bounds:[number,number,number,number,number,number]=[Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity];
 for(let corner=0;corner<8;corner++){
  const x=box[corner&1?3:0]!*p[8]!,y=box[corner&2?4:1]!*p[9]!,z=box[corner&4?5:2]!*p[10]!,qx=p[4]!,qy=p[5]!,qz=p[6]!,qw=p[7]!;
  const tx=2*(qy*z-qz*y),ty=2*(qz*x-qx*z),tz=2*(qx*y-qy*x);
  const point=[p[0]!+x+qw*tx+qy*tz-qz*ty,p[1]!+y+qw*ty+qz*tx-qx*tz,p[2]!+z+qw*tz+qx*ty-qy*tx];
  const margin=1e-5*(1+Math.abs(p[0]!)+Math.abs(p[1]!)+Math.abs(p[2]!)+Math.abs(x)+Math.abs(y)+Math.abs(z)+(Math.abs(qw)+Math.abs(qx)+Math.abs(qy)+Math.abs(qz))*(Math.abs(tx)+Math.abs(ty)+Math.abs(tz)));
  for(let k=0;k<3;k++){bounds[k]=Math.min(bounds[k]!,point[k]!-margin);bounds[k+3]=Math.max(bounds[k+3]!,point[k]!+margin);}
 }
 return bounds.every(Number.isFinite)?bounds:undefined;
}

type Member={eid:number;mesh:number;meshRow:number;poseRow:number;materialType:number;materialRow:number;pose:Float32Array;worldFromSource?:Float32Array;seeded:boolean;historyReady:boolean;initialBoundsFrame:number;bounds?:SpatialBounds;formBounds?:SpatialBounds;boundsAuthority?:PosedBoundAuthority;poseRevision?:number;gpuIndexed?:boolean};
type Population={version:number;meshes:Map<number,number>;members:Member[]};
export interface SourceViewInstance {readonly eid:number;readonly mesh:number;readonly bounds?:SpatialBounds;readonly boundsAuthority?:PosedBoundAuthority;readonly poseRevision?:number;readonly nativePoseCurrent?:boolean;readonly settling:boolean;readonly boundsPending:boolean;readonly worldFromSource?:Readonly<Float32Array>}
/** perf-impl-95: an octree node the caller found adequate, as ONE representation. */
export interface SourceViewParent {readonly bounds:SpatialBounds;readonly instances:readonly SourceViewInstance[];readonly key:number}
export interface SourceViewWorkset {readonly instances:readonly SourceViewInstance[];readonly parents?:readonly SourceViewParent[];readonly exterior:boolean}
/** A producer-owned environment fact. The engine cannot infer whether a
 * camera is in a room from separate source bounds: a ring of walls can enclose
 * an eye while every wall's own box remains open above it. The world producer
 * therefore supplies the space result from its actual occupancy/navigation
 * authority. `unknown` is required while that authority is incomplete. */
export type SourceEnvironmentClass='exterior'|'interior'|'unknown';
export interface SourceEnvironmentAuthority{
 readonly revision:number;
 classify(eye:readonly [number,number,number],sourceVersion:number):SourceEnvironmentClass;
}
interface SourceEnvironmentState{authority?:SourceEnvironmentAuthority}
/** Shared world resource used by scene/world producers to publish the current
 * environment certificate. It is empty by default; absence never turns an
 * interior or unknown view into an exterior view. */
export const SourceEnvironment:Resource<SourceEnvironmentState>={
 key:Symbol.for('shallot-main.source-environment-authority'),
 create:()=>({}),
};
export function registerSourceEnvironmentAuthority(world:World,authority:SourceEnvironmentAuthority):()=>void{
 const state=world.resource(SourceEnvironment),previous=state.authority;state.authority=authority;
 return ()=>{if(state.authority===authority)state.authority=previous;};
}
class SourceWorkset{
 private readonly world:World;
 private readonly index=new SpatialIndex<number,Member>();
 private readonly members=new Map<number,Member>();
 private readonly meshRows=new Map<number,Member>();
 private readonly poseRows=new Map<number,Member>();
 private readonly meshMembers=new Map<number,Set<number>>();
 private readonly dirty=new Set<number>();
 private readonly interpolating=new Set<number>();
 private readonly settling=new Set<number>();
 private readonly uncertain=new Set<number>();
 private readonly materialSources=new Set<number>();
 /** Reverse index for changed material rows. A source table notification is
  * already keyed by (type,row); do not turn it back into a whole-world scan. */
 private readonly materialRows=new Map<number,Map<number,Set<number>>>();
 private enclosure?:{version:number;bounds:SpatialBounds};
 private population?:Population;private populationVersion=0;
 private readonly unsubscribe:(()=>void)[]=[];
 private version=0;private frame=-1;private alpha=Number.NaN;private fixedTick=-1;
 constructor(world:World){
  this.world=world;
  globalTransformTable(world);
  const poses=world.resource(GlobalTransformHistory).current!;
  this.unsubscribe.push(world.resource(Meshes).observe(handle=>{for(const eid of this.meshMembers.get(handle)??[])this.dirty.add(eid);}),world.observeMembership(MeshInstance,(eid,present)=>{
   if(present)this.dirty.add(eid);else this.remove(eid);
  }),world.observeMembership(GlobalTransform,(eid)=>this.dirty.add(eid)),
  meshInstanceTable(world).observeRows((row)=>{const member=this.meshRows.get(row);if(member)this.dirty.add(member.eid);}),
  poses.observeRows((row,present)=>{
   const member=this.poseRows.get(row);if(!member)return;
   if(!present){member.seeded=false;member.historyReady=false;member.worldFromSource=undefined;this.settling.add(member.eid);}
   this.dirty.add(member.eid);
  }));
  for(const eid of world.query([MeshInstance]))this.dirty.add(eid);
 }
 private observeMaterialSources():void{
  const sources=this.world.resource(MaterialTypes).sources;
  for(let type=0;type<sources.length;type++){
   const source=sources[type];if(!source||this.materialSources.has(type))continue;
   this.materialSources.add(type);
   this.unsubscribe.push(source.table.observeRows((row)=>{
    const members=this.materialRows.get(type)?.get(row);if(!members)return;
    for(const eid of members)if(this.members.has(eid))this.dirty.add(eid);
   }));
  }
 }
 private indexMaterialMember(member:Member):void{
  let rows=this.materialRows.get(member.materialType);if(!rows){rows=new Map();this.materialRows.set(member.materialType,rows);}
  let members=rows.get(member.materialRow);if(!members){members=new Set();rows.set(member.materialRow,members);}
  members.add(member.eid);
 }
 private unindexMaterialMember(member:Member):void{
  const rows=this.materialRows.get(member.materialType),members=rows?.get(member.materialRow);if(!members)return;
  members.delete(member.eid);if(!members.size)rows!.delete(member.materialRow);if(!rows!.size)this.materialRows.delete(member.materialType);
 }
 private remove(eid:number):void{
  const member=this.members.get(eid);if(!member)return;
  this.unindexMaterialMember(member);
  this.meshRows.delete(member.meshRow);this.poseRows.delete(member.poseRow);
  const meshMembers=this.meshMembers.get(member.mesh);meshMembers?.delete(eid);if(!meshMembers?.size)this.meshMembers.delete(member.mesh);
  this.members.delete(eid);this.index.delete(eid);this.dirty.delete(eid);this.settling.delete(eid);this.interpolating.delete(eid);this.uncertain.delete(eid);this.version++;this.populationVersion++;
 }
 private sync():void{
  const world=this.world,alpha=Number.isFinite(world.time.fixedAlpha)?world.time.fixedAlpha:-1,tick=world.time.fixedTick;
  if(this.frame===world.gpu.frame&&this.alpha===alpha&&this.fixedTick===tick&&!this.dirty.size)return;
  // Native previous/current can change on an otherwise unchanged fixed tick:
  // promotion is not a source-row write. Refresh only the maintained moving
  // members, including producer spheres transformed by that native pose.
  const poseHistoryChanged=this.alpha!==alpha||this.fixedTick!==tick;
  this.frame=world.gpu.frame;this.alpha=alpha;this.fixedTick=tick;this.observeMaterialSources();
  if(poseHistoryChanged)for(const eid of this.interpolating)this.dirty.add(eid);
  const meshes=world.resource(Meshes),meshTable=meshInstanceTable(world),history=world.resource(GlobalTransformHistory),poses=history.current!;
  for(const eid of this.settling)if(world.gpu.frame< this.members.get(eid)?.initialBoundsFrame!)this.dirty.add(eid);
  for(const eid of this.dirty){
   if(!world.has(eid,MeshInstance)){this.remove(eid);continue;}
   const mesh=world.storage(MeshInstance).mesh.get(eid),meshRow=meshTable.rowIndex(eid),poseRow=poses.rowIndex(eid);
   let member=this.members.get(eid),newMember=false,materialChanged=false;
   const materialType=world.has(eid,MeshMaterial)?world.storage(MeshMaterial).type.get(eid):0;
   const materialRow=world.has(eid,MeshMaterial)?world.storage(MeshMaterial).material.get(eid):0;
   if(!member){member={eid,mesh,meshRow,poseRow,materialType,materialRow,pose:new Float32Array(12),seeded:false,historyReady:false,initialBoundsFrame:world.gpu.frame+8};this.members.set(eid,member);this.settling.add(eid);newMember=true;}
   else if(member.materialType!==materialType||member.materialRow!==materialRow){this.unindexMaterialMember(member);materialChanged=true;}
   const meshChanged=member.mesh!==mesh;
   if(newMember||meshChanged)this.populationVersion++;
   if(meshChanged){const previous=this.meshMembers.get(member.mesh);previous?.delete(eid);if(!previous?.size)this.meshMembers.delete(member.mesh);}
   let meshMembers=this.meshMembers.get(mesh);if(!meshMembers){meshMembers=new Set();this.meshMembers.set(mesh,meshMembers);}meshMembers.add(eid);
   if(member.meshRow!==meshRow)this.meshRows.delete(member.meshRow);
   if(member.poseRow!==poseRow){this.poseRows.delete(member.poseRow);member.seeded=false;member.historyReady=false;member.worldFromSource=undefined;this.settling.add(eid);}
   member.mesh=mesh;member.meshRow=meshRow;member.poseRow=poseRow;member.materialType=materialType;member.materialRow=materialRow;
   if(newMember||materialChanged)this.indexMaterialMember(member);
   if(meshRow>=0)this.meshRows.set(meshRow,member);if(poseRow>=0)this.poseRows.set(poseRow,member);
   let bounds:SpatialBounds|undefined,formBounds:SpatialBounds|undefined,boundsAuthority:PosedBoundAuthority|undefined;
   if(poseRow>=0&&world.has(eid,GlobalTransform)){
    const nativePoseCurrent=readNativeInterpolatedGlobalTransform(world,eid,member.pose);
    if(nativePoseCurrent){
     member.seeded=true;
     const materialState=world.resource(MaterialTypes),material=materialState.types[materialType],source=materialState.sources[materialType];
     const native=meshes.get(mesh as MeshHandle);
     const override=meshRow>=0?[0,1,2,3].map(k=>meshTable.view.getFloat32(meshRow*meshTable.rowBytes+CULL_BOUNDS_OFFSET+k*4,true)):undefined;
     const resolved=resolvePosedBound({material,source,materialRow,override,nativeSphere:native?.bounds,pose:member.pose});
     const indexedBound=resolveGpuIndexedPosedBound(native);
     bounds=indexedBound?.bounds??resolved.bounds;boundsAuthority=indexedBound?'gpu-indexed-voxel-posed-aabb-v1':resolved.authority;
     member.gpuIndexed=!!(native as {readonly gpuIndexedSource?:unknown}|undefined)?.gpuIndexedSource;member.poseRevision=indexedBound?.revision;
     if(boundsAuthority==='native-affine'&&native?.positionBounds){
      formBounds=posedBox(native.positionBounds,member.pose);
     }
     const constructionPose=boundsAuthority==='native-affine';
     if(constructionPose){
      member.worldFromSource=sourcePoseMatrix(member.pose,member.worldFromSource);
     }else{
      member.worldFromSource=undefined;
     }
     member.historyReady=!!bounds;
     if(bounds){this.settling.delete(eid);}else{this.settling.add(eid);}
     if(bounds&&isNativeGlobalTransformInterpolating(world,eid))this.interpolating.add(eid);else this.interpolating.delete(eid);
    }else{
     member.historyReady=false;member.worldFromSource=undefined;this.interpolating.delete(eid);
     this.settling.add(eid);
    }
   }
   // Mesh membership changes the cached candidate counts even when its
   // mutable Member retains an identical sphere and object identity.
   // Candidate COUNTS must still bound the native GPU SPHERE culler, even
   // where that culler includes geometry outside the frustum. Tightening
   // those counts to the form box under-reserves its real indirect stream.
   const formChanged=member.formBounds===undefined?formBounds!==undefined:formBounds===undefined||member.formBounds.some((value,k)=>value!==formBounds![k]);
   member.bounds=bounds;member.formBounds=formBounds;member.boundsAuthority=boundsAuthority;
   if(bounds)this.uncertain.delete(eid);else this.uncertain.add(eid);
   if(this.index.set(eid,bounds,member)||meshChanged||formChanged)this.version++;
  }
  this.dirty.clear();
 }
 visible(slot:number):ReadonlyMap<number,number>|undefined{
  this.sync();if(slot<0||slot>=this.world.resource(RenderContext).viewCount)return;
  // Storage reservation is the complete source population, not a second
  // camera selector. The native GPU indirect draw owns its live membership.
  let held=this.population;
  if(!held){held={version:-1,meshes:new Map(),members:[]};this.population=held;}
  if(held.version!==this.populationVersion){held.meshes.clear();held.members.length=0;for(const member of this.members.values()){held.meshes.set(member.mesh,(held.meshes.get(member.mesh)??0)+1);held.members.push(member);}held.version=this.populationVersion;}
  return held.meshes;
 }
 /** G4 B2: every octree node of two or more members, view-independent, with
  * its depth and stable id: the compile-time parent candidates
  * (LOD candidates). Settling members are listed;
  * the candidate compiler keeps them out of legacy groups. */
 candidates():readonly {readonly key:number;readonly depth:number;readonly instances:readonly SourceViewInstance[]}[]{
  this.sync();
  return this.index.candidates().map(node=>({key:node.key,depth:node.depth,instances:node.members.map(member=>this.instance(member))}));
 }
 view(slot:number,eye:ArrayLike<number>):SourceViewWorkset|undefined{
  if(!this.visible(slot))return;
  const held=this.population!;
  return {instances:held.members.map(member=>this.instance(member)),exterior:this.exterior(eye)};
 }
 private instance(member:Member):SourceViewInstance{
  return {eid:member.eid,mesh:member.mesh,bounds:member.formBounds??member.bounds,boundsAuthority:member.boundsAuthority,poseRevision:member.poseRevision,nativePoseCurrent:member.historyReady&&member.boundsAuthority==='native-affine'?true:undefined,settling:this.settling.has(member.eid),worldFromSource:member.worldFromSource,
   // A paused fixed clock or continuous motion must never defer forever.
   // Eight drawing ticks bound only this initial wait, not source coverage.
   boundsPending:this.settling.has(member.eid)&&this.world.gpu.frame<member.initialBoundsFrame};
 }
 private exterior(eye:ArrayLike<number>):boolean{
  // A producer-owned space result is stronger than the fallback scene AABB,
  // but only its explicit EXTERIOR value admits the cheap frontier. Interior
  // and unknown are both deliberately false; a provider error or malformed
  // revision is also false. The provider owns its compiled enclosure,
  // occupancy or navigation lookup, so camera movement does not make MAIN
  // rediscover source geometry here.
  if(![eye[0],eye[1],eye[2]].every(Number.isFinite))return false;
  const authority=this.world.resource(SourceEnvironment).authority;
  if(authority){
   if(!Number.isSafeInteger(authority.revision)||authority.revision<0)return false;
   let classification:SourceEnvironmentClass;
   try{classification=authority.classify([eye[0]!,eye[1]!,eye[2]!],this.version);}catch{return false;}
   return classification==='exterior';
  }
  // No producer authority is available. Retain the old conservative proof for
  // generic examples; it can only admit a camera outside the complete known
  // source envelope and therefore cannot weaken interior protection.
  // Pending resident bounds cannot veto an independent complete-world space
  // authority above; those instances retain their full producer individually.
  if(this.dirty.size||this.uncertain.size||!this.members.size)return false;
  if(this.enclosure?.version!==this.version){
   const bounds:[number,number,number,number,number,number]=[Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity];
   for(const member of this.members.values()){const b=(member.formBounds??member.bounds)!;for(let k=0;k<3;k++){bounds[k]=Math.min(bounds[k]!,b[k]!);bounds[k+3]=Math.max(bounds[k+3]!,b[k+3]!);}}
   this.enclosure={version:this.version,bounds};
  }
  const bounds=this.enclosure.bounds;
  for(let k=0;k<3;k++)if(eye[k]!<bounds[k]!||eye[k]!>bounds[k+3]!)return true;
  return false;
 }
  dispose():void{for(const stop of this.unsubscribe)stop();this.index.clear();this.members.clear();this.meshRows.clear();this.poseRows.clear();this.meshMembers.clear();this.materialRows.clear();this.dirty.clear();this.settling.clear();this.interpolating.clear();this.uncertain.clear();this.materialSources.clear();this.enclosure=undefined;this.population=undefined;}
}
const key={create(world:World){const state=new SourceWorkset(world);world.onDispose(()=>state.dispose());return state;}};
export function initializeSourceWorkset(world:World):void{world.resource(key);}
/** Candidate counts bound the native packed instance stream before material
 * extraction. Unknown/moving instances remain candidates; the native GPU
 * culler and extraction overflow check still own exact visibility/extents. */
export function visibleSourceMeshes(world:World,slot:number):ReadonlyMap<number,number>|undefined{return world.resource(key).visible(slot);}
/** Return the complete source population that bounds visibleSourceMeshes.
 * This is an engine-owned identity seam, not a mesh/name census. */
export function visibleSourceInstances(world:World,slot:number):readonly SourceViewInstance[]|undefined{return world.resource(key).view(slot,[0,0,0])?.instances;}
/** G4 B2 compile-time parent candidates (every octree node, any view). */
export function sourceCandidateNodes(world:World):readonly {readonly key:number;readonly depth:number;readonly instances:readonly SourceViewInstance[]}[]{return world.resource(key).candidates();}
export function sourceViewWorkset(world:World,slot:number,eye:ArrayLike<number>):SourceViewWorkset|undefined{return world.resource(key).view(slot,eye);}
