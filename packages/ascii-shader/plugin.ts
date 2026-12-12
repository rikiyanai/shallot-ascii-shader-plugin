import {type Plugin,type World,Camera,GlobalTransform,DirectionalLight,unpackColor} from '@dylanebert/shallot';
import {DepthPrepassRequests,FinalPresentationPasses,MainPassSystem,PrepareViewsSystem,RenderContext,TonemappingSystem,VIEW_BYTES,Views,PhaseGeometryCapture,type View} from '@dylanebert/shallot/rendering';
import {BeginFrameSystem,requestCanvasPresentationTicket} from '@dylanebert/shallot/rendering';
import {CompletedFrameQueue} from './completed-frame-queue.ts';
import {PresentationLedger} from './presentation-ledger.ts';
import {Fog} from '@dylanebert/shallot/extras';
import {cellMatrix,type CellMatrix} from './cell-matrix.ts';
import {MeshRenderPlugin,StandardRenderingPlugin,visitMaterialGeometry} from '@dylanebert/shallot/standard/rendering';
import nativeFont from './native-glyphs.json' with {type:'json'};
type MaterialGeometryDraw=Parameters<Parameters<typeof visitMaterialGeometry>[2]>[0];
import type {NativeFrame} from './native-construction.ts';
import {NativePublication} from './publication.ts';
import {TextureBlit} from './texture-blit.ts';
import {Articulation,type ArticulationResult} from './b4-articulation.ts';
import {PartSources} from './mesh-part-graph.ts';
import type {PhaseGeometryDraw} from '@dylanebert/shallot/rendering';
import {NativePresentation,type PresentedNativeFrame} from './native-presentation.ts';
import {plainText,type PresentationMode} from './text/text-frame.ts';
import {SurfaceFields,pruneInactiveSurfaceFields,SURFACE_FACE_ATTACHMENT_BYTES,type SurfaceField} from './surface-fields.ts';
import {collectNativeLabels} from './shallot-text.ts';
import {residentLabelGlyphs} from './semantic-text.ts';
import {createFrameStateNotice,disposeFrameState,publishFrameState,publishFrameStateNotice} from './frame-state.js';
import {applyMobileUiAppearance,supportsTouchControls} from './input/controls.ts';
import {exportResidentFrame,residentFrameState,type ResidentNativeSnapshot,type ResidentFrameState} from './resident-native-frame.ts';
import {AppearanceHash,StillParts,StillWorld} from './still-view.ts';

interface ComparisonView {readonly camera:string;readonly rect:{x:number;y:number;width:number;height:number};readonly extent:readonly [number,number];readonly clipFromWorld:readonly number[];readonly viewFromWorld:readonly number[]}
interface ComparisonSource {readonly world:number;readonly target:number;readonly serial:number;readonly engineFrame:number;readonly entities:readonly (readonly [number,number])[];readonly views:readonly ComparisonView[]}
export interface MainTextFrame extends PresentedNativeFrame {readonly comparison:ComparisonSource;readonly construction:{readonly sourceLines:number;readonly omitted:readonly string[];readonly metrics:NativeFrame['metrics']}}
type ResidentMainSnapshot=ResidentNativeSnapshot&{readonly comparison:ComparisonSource;readonly sourceRevision:number;readonly original?:GPUTexture};
interface CameraRecord {sourceRevision:number;played:Promise<ArticulationResult>;releaseField?:()=>void;camera:string;cameraEntity:number;rect:{x:number;y:number;width:number;height:number}}
interface TargetState {publication:NativePublication<MainTextFrame>;presentation:NativePresentation;resident?:ResidentMainSnapshot;ready:CompletedFrameQueue<ResidentMainSnapshot>;still?:{parts:StillParts;world:StillWorld;frame:number;serial:number};appearance?:AppearanceHash;native?:GPUTexture;scaledPage?:GPUTexture;pending:boolean;inFlight:number;serial:number;width:number;height:number;frame?:NativeFrame;error?:string}
interface TargetJob {mode:PresentationMode;cpuEncodeMs?:number;state:TargetState;source:GPUTexture;native?:GPUTexture;records:CameraRecord[];width:number;height:number;serial:number;engineFrame:number;error?:string;comparison:ComparisonSource;retirementRegistered?:boolean;/** The frame has been submitted and the queue fence owns these resources. */retirementSubmitted?:boolean;retired?:boolean}
export interface MainRendererController {
  ascii:boolean;underlay:boolean;overlay:boolean;mode:PresentationMode;
  paused:boolean;pause(paused:boolean):void;
  rows:number|undefined;
  readonly pending:boolean;
  readonly pendingStage?:string;
  readonly pendingSince?:number;
  onState?:()=>void;
  readonly frames:ReadonlyMap<number,MainTextFrame>;
  readonly residentFrames:ReadonlyMap<number,ResidentFrameState>;
  exportText():Promise<readonly MainTextFrame[]>;
  /** perf-impl-121: demand one fresh canvas presentation (read/export consumers); resolves at the
   * submission of the next frame that presented a canvas. Starts no capture. */
  requestPresentation():Promise<void>;
  readonly errors:readonly string[];
}
interface MainState {
  matrix:CellMatrix;worldPathsPreparation?:Promise<void>;
  status?:HTMLElement;notice?:HTMLElement;
  articulation:Articulation;parts:PartSources;fields:Map<number,SurfaceFields>;blit:TextureBlit;targets:Map<number,TargetState>;jobs:TargetJob[];abandonedJobs:Set<TargetJob>;
  displayedSnapshots:Map<number,ResidentMainSnapshot>;retiredSnapshots:ResidentMainSnapshot[];
  primaryFields:WeakMap<View,{field:SurfaceField;frame:number;sourceRevision:number;materials:readonly MaterialGeometryDraw[]}>;
  controller:{ascii:boolean;underlay:boolean;overlay:boolean;mode:PresentationMode;paused:boolean;rows:number|undefined;readonly pending:boolean;readonly pendingStage?:string;readonly pendingSince?:number;onState?:()=>void;pause(paused:boolean):void;exportText():Promise<readonly MainTextFrame[]>;requestPresentation():Promise<void>;frames:Map<number,MainTextFrame>;residentFrames:Map<number,ResidentFrameState>;errors:string[]};world:number;serial:number;disposed:boolean;pauseLatched:boolean;
}
let nextWorld=0;
const stateKey={create:()=>({current:undefined as MainState|undefined})};
/** A scene's authored feature lines (the lines an author chose: a brow, a fold, a limb's turn), world space:
 * [x,y,z,rank] per point, rank < 0 on a line's first point. MAIN draws their visible parts with its other lines. */
export const FeatureLines={create:()=>({points:undefined as Float32Array|undefined,tones:undefined as Float32Array|undefined,roles:undefined as Uint32Array|undefined})};
const glyphs=nativeFont.glyphs;

function releaseSnapshot(snapshot:ResidentMainSnapshot):void{
 for(const result of snapshot.results)result.resident?.release();snapshot.original?.destroy();
}
function fail(state:MainState,error:unknown):void{
  const message=error instanceof Error?error.message:String(error);if(state.controller.errors.at(-1)===message)return;state.controller.errors.push(message);if(state.controller.errors.length>64)state.controller.errors.shift();console.error('MAIN construction:',message);
  if(state.status)publishFrameState(state.controller,state.status,state.notice);
}
/** A target skipped after one stacked camera has already recorded commands is
 * not an ordinary failed job. Its candidate mask/native textures and literal
 * feeds belong to the open host encoder and must survive until that encoder's
 * queue fence. The old displayed target state is intentionally untouched. */
function retireSkippedTarget(job:TargetJob):void{
 if(job.retired)return;
 job.retired=true;
 void Promise.allSettled(job.records.map(record=>record.played)).then(settled=>{
  for(const result of settled)if(result.status==='fulfilled')result.value.resident?.release();
  job.native?.destroy();job.native=undefined;
  for(const record of job.records){record.releaseField?.();record.releaseField=undefined;}
 });
}
/** Bind skipped-target retirement to the owning frame fence. The callback is
 * one-shot even if disposal races the fence's success/rejection handler. */
export function scheduleSkippedTargetRetirement<T extends {retirementSubmitted?:boolean;retired?:boolean}>(jobs:readonly T[],fence:Promise<void>|undefined,retire:(job:T)=>void):void{
 // Submission ownership begins when this callback runs, not when the queue
 // fence settles. Disposal before this point may retire the unsent job; after
 // this point the fence must be allowed to settle before destruction.
 const submitted=jobs.filter(job=>!job.retirementSubmitted&&!job.retired);
 for(const job of submitted)job.retirementSubmitted=true;
 const release=():void=>{for(const job of submitted){if(job.retired)continue;retire(job);}};
 if(fence)void fence.then(release,release);else release();
}
function displayView(view:Pick<View,'canvas'|'context'>):boolean{
 // attachTexture is scene data (reflections, trails, height maps), not a
 // second user presentation. Only attachCanvas opts into MAIN replacement.
 // Stacked/viewport cameras inherit the same canvas/context from Core.
 return !!view.canvas&&!!view.context;
}

/** Runs inside the engine colour phase, BEFORE its postFX. The original
 * MainPass records commands but does not raster a second beauty image. */
/** A2: an indirect draw whose record is a material draw's (same indirect buffer and offset) replays
 * its mesh's part graph: the source's field domain and corner heights (mesh-part-graph PartSources). */
function sourced(state:MainState,draws:readonly PhaseGeometryDraw[],materials:readonly MaterialGeometryDraw[]){
 const records=new Map<GPUBuffer,Map<number,MaterialGeometryDraw>>();
 const record=(buffer:GPUBuffer,offset:number,m:MaterialGeometryDraw)=>{const at=records.get(buffer)??new Map();at.set(offset,m);records.set(buffer,at);};
 // The transparent phase draws a mesh from its own indirect runs (engine patch TRUEFF_MAIN_TRANSPARENT_RUNS_1201).
 for(const m of materials)if(m.indirect&&m.sourceGeometry){record(m.indirect,m.indirectOffset,m);for(const o of m.transparent?.offsets??[])record(m.transparent!.indirect,o,m);}
 return draws.map(draw=>{
  const m=draw.command==='draw-indexed-indirect'?records.get(draw.arguments[0] as GPUBuffer)?.get(Number(draw.arguments[1])):undefined;
  const part=state.parts.source(m?.sourceGeometry);
  return part?{draw,sourceDomain:part.domain,heights:{buffer:part.heights,corners:part.corners},junctions:{buffer:part.junctions,vertexBase:m?.vertexBase??0}}:{draw};
 });
}
function primaryAppearance(world:World,view:View,eid:number,state:MainState):void{
 // Keep at most three independently retained SAME-pose jobs in flight.
 // Waiting for CPU status readback before encoding the next native field
 // otherwise caps moving text at every other display frame.
 if(state.controller.paused||(view.target!==undefined&&(state.targets.get(view.target)?.inFlight??0)>=3))return;
 const encoder=world.frameEncoder()!,materials:MaterialGeometryDraw[]=[];
 visitMaterialGeometry(world,view.slot,draw=>materials.push(draw));
 let fields=state.fields.get(eid);if(!fields){fields=new SurfaceFields(world.gpu.device!);state.fields.set(eid,fields);}
 const offset=view.slot*VIEW_BYTES/4,staging=world.resource(RenderContext).viewStaging;
 const color=unpackColor(world.storage(Camera).clearColor.get(eid));
 const field=fields.begin(encoder,view.width,view.height,new Float32Array(staging.slice(offset+36,offset+52)),{primary:true,clearValue:view.sortedIndexForTarget?[0,0,0,0]:[color.r,color.g,color.b,1]});
 fields.appendAll(encoder,field,sourced(state,world.resource(PhaseGeometryCapture).views.get(view)??[],materials));
 // Compiled MAIN consumes the retained material field directly. It does not
 // need a full-canvas colour image or the original post-processing chain.
 state.primaryFields.set(view,{field,frame:world.gpu.frame,sourceRevision:state.parts.revision,materials});
}

function build(world:World):void{
  const state=world.resource(stateKey).current;if(!state)return;
  // Publish immutable world input before pause/still decisions, just as an
  // arriving part graph does. A paused or stable view must see its revision.
  const worldFeatures=world.resource(FeatureLines),worldTasks=state.parts.lines(worldFeatures.points,worldFeatures.tones,worldFeatures.roles);
  // World.pause freezes virtual time, not draw. Stop producing jobs while the
  // already submitted job drains; otherwise rAF observers see pending forever.
  // A paused text snapshot predates an optional selected-line view. Allow
  // one job at frozen virtual time to add that comparison, then latch again.
  const missingDrawing=state.controller.underlay&&[...state.targets.values()].some(target=>!target.pending&&target.resident?.results.some(result=>!result.resident?.underdrawing));
  const missingSources=state.controller.ascii&&!state.parts.compiling&&[...state.targets.values()].some(target=>!target.pending&&target.resident&&target.resident.sourceRevision!==state.parts.revision);
  const missingFrozenFrame=state.controller.ascii&&!state.pauseLatched&&![...state.targets.values()].some(target=>target.pending);
  if(state.controller.paused&&!missingDrawing&&!missingSources&&!missingFrozenFrame){state.jobs=[];return;}
  if(state.controller.paused)state.pauseLatched=false;
  const cpuStart=performance.now(),encoder=world.frameEncoder()!,device=world.gpu.device!,serial=++state.serial;
  const owners=new Map(world.entities().map(eid=>[eid,world.ref(eid)]));
  const jobs=new Map<number,TargetJob>();
  if(!state.controller.ascii){
    state.jobs=[];
    pruneInactiveSurfaceFields(state.fields,new Set<number>(),[...state.targets.values()].some(target=>target.pending));
    return;
  }
  const worldPaths=!!worldFeatures.points?.length;
  if(worldPaths&&!state.articulation.worldPathsReady){
    state.jobs=[];
    state.worldPathsPreparation??=state.articulation.prepareWorldPaths().then(()=>{if(!state.disposed)state.pauseLatched=false;},error=>{if(!state.disposed)fail(state,error);});
    return;
  }
  const materialViews=new Map<number,readonly MaterialGeometryDraw[]>();
  for(const [eid,view]of world.resource(Views)){
    if(!displayView(view)||!view.present||!view.depth||!view.surfaceTexture||view.target===undefined)continue;
    const primary=state.primaryFields.get(view);
    let materials:readonly MaterialGeometryDraw[];
    if(primary?.frame===world.gpu.frame)materials=primary.materials;
    else{const current:MaterialGeometryDraw[]=[];visitMaterialGeometry(world,view.slot,draw=>current.push(draw));materials=current;}
    materialViews.set(eid,materials);
  }
  // A view/camera can leave the World without ending the World itself.  Do not
  // leave its five native field textures owned forever; a pending target keeps
  // all owners until its SAME-pose job releases and submits them.
  pruneInactiveSurfaceFields(state.fields,new Set(materialViews.keys()),[...state.targets.values()].some(target=>target.pending));
  // STILL EXAMPLE VIEW (frame cost, 2026-11-13; still-view.ts). A target whose
  // every input equals its last started, published job's starts no job: the
  // displayed tape keeps being presented. Any difference, including one only
  // the engine's GPU work shows (appearance hash), starts a job as before.
  // A blank page (no glyph) or one with unresolved forms is never still:
  // blank is not an output; it keeps starting jobs.
  const frame=world.gpu.frame,stillParts=new Map<number,StillParts>(),stillTargets=new Set<number>(),viewStaging=world.resource(RenderContext).viewStaging;
  for(const [eid,view]of world.resource(Views)){
    if(!displayView(view)||!view.present||!view.depth||!view.surfaceTexture||view.target===undefined)continue;
    let parts=stillParts.get(view.target);
    if(!parts){parts=new StillParts();stillParts.set(view.target,parts);parts.push('controller',state.controller.ascii,state.controller.underlay,state.controller.overlay,state.controller.mode,state.matrix.rows);parts.pushArray('light',keyLight(world));parts.pushArray('fog',sceneFog(world));}
    // A stationary image can gain source-attached construction after its
    // worker finishes. Keep both the installed and captured-field revisions.
    parts.push('source-parts',state.parts.revision,state.primaryFields.get(view)?.sourceRevision);
    const offset=view.slot*VIEW_BYTES/4,surface=view.surfaceTexture;
    parts.push('view',eid,view.slot,view.camera,view.width,view.height,surface.width,surface.height,surface.format,view.viewport?.x,view.viewport?.y,view.viewport?.width,view.viewport?.height,world.storage(Camera).antialias.get(eid));
    parts.pushArray('view',viewStaging.subarray(offset,offset+VIEW_BYTES/4));parts.pushArray('view',view.viewFromWorld);
    parts.push('labels',JSON.stringify(collectNativeLabels(world,eid,new Float32Array(viewStaging.slice(offset,offset+16)),view.viewport?{...view.viewport}:{x:0,y:0,width:surface.width,height:surface.height})));
    for(const draw of materialViews.get(eid)??[]){parts.push('materials',draw.name,draw.indices,draw.indirect,draw.indirectOffset,draw.vertexBase,draw.indexBase,draw.vertexCapacity,draw.instanceCapacity,draw.cullMode,draw.mesh,draw.sourceGeometry?.revision,draw.sourceGeometry?.positions);parts.push('material-groups',...draw.groups);}
    for(const draw of world.resource(PhaseGeometryCapture).views.get(view)??[]){
      parts.push('phase',draw.renderer,draw.stage,draw.stableId,draw.stablePart,draw.ordinal,draw.pipeline,draw.recipe,draw.command,draw.index?.buffer,draw.index?.format,draw.index?.offset,draw.index?.size);
      for(const argument of draw.arguments)if(Array.isArray(argument))parts.push('phase',argument.length,...argument);else parts.push('phase',argument);
      for(const vertex of draw.vertices)parts.push('phase',vertex.slot,vertex.buffer,vertex.offset,vertex.size);
      parts.pushArray('phase',draw.viewport);parts.pushArray('phase',draw.scissor);
      for(const group of draw.groups){parts.push('phase-groups',group.index,group.group);parts.pushArray('phase-groups',group.offsets);}
    }
  }
  for(const [target,parts]of stillParts){
    const targetState=state.targets.get(target),last=targetState?.still,completed=targetState?.ready.latest??targetState?.resident;
    if(targetState?.pending&&last&&!parts.differs(last.parts)&&!last.world.differs(world)){stillTargets.add(target);continue;}
    const reason=!targetState||!last?'first':completed?.serial!==last.serial?'unpublished':!completed!.results.some(result=>(result.resident?.glyphCount??0)>0)||completed!.results.some(result=>result.unresolved.length>0)?'blank':parts.differs(last.parts)||last.world.differs(world)||(targetState.appearance?.state(frame)??'appearance-pending');
    if(reason===''||reason==='appearance-wait'||reason==='appearance-blip')stillTargets.add(target);
  }
  // A target, including all of its stacked/viewport cameras, owns one coherent
  // publication. Character size is independent of camera render resolution.
  // STACKED CAMERAS (patch_vmocclude): each target's views highest Camera.order
  // first, so a camera's articulation is sealed before the cameras it covers;
  // targets keep their first-seen order. One camera per target is unchanged.
  const cameraOrder=(eid:number)=>world.storage(Camera).order.get(eid);
  const byTarget=new Map<number,[number,View][]>();
  for(const [eid,view]of world.resource(Views)){if(!displayView(view)||!view.present||!view.depth||!view.surfaceTexture||view.target===undefined)continue;let list=byTarget.get(view.target);if(!list){list=[];byTarget.set(view.target,list);}list.push([eid,view]);}
  const presenting=[...byTarget.values()].flatMap(list=>list.length>1?[...list].sort(([a],[b])=>cameraOrder(b)-cameraOrder(a)):list);
  const skippedTargets=new Set<number>();
  for(const [eid,view]of presenting){
    if(!displayView(view)||!view.present||!view.depth||!view.surfaceTexture||view.target===undefined)continue;
    const target=view.target;if(skippedTargets.has(target))continue;let targetState=state.targets.get(target);
    if(!targetState){targetState={publication:new NativePublication<MainTextFrame>(device,glyphs),presentation:new NativePresentation(glyphs,nativeFont.fontSha256),pending:false,inFlight:0,serial:0,width:0,height:0,ready:new CompletedFrameQueue(releaseSnapshot)};state.targets.set(target,targetState);}
    targetState.width=view.surfaceTexture.width;targetState.height=view.surfaceTexture.height;
    targetState.ready.discard(snapshot=>snapshot.width!==targetState!.width||snapshot.height!==targetState!.height);
    if(targetState.inFlight>=3||stillTargets.has(target))continue;
    let job=jobs.get(target);
    if(!job){
      const source=view.surfaceTexture,width=source.width,height=source.height;
      // Every job keeps its same-pose mesh: the comparison toggle shows the pose of the text shown.
      const native=device.createTexture({label:'MAIN same-frame original comparison',size:[width,height],format:source.format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});
      job={mode:state.controller.mode,state:targetState,source,native,records:[],width,height,serial,engineFrame:world.gpu.frame,
        comparison:{world:state.world,target,serial,engineFrame:world.gpu.frame,entities:[...owners],views:[]}};jobs.set(target,job);
    }
    try{
    const offset=view.slot*VIEW_BYTES/4;
    const staging=world.resource(RenderContext).viewStaging;
    const clip=new Float32Array(staging.slice(offset,offset+16));
    const matrix=view.viewFromWorld!;
    let fields=state.fields.get(eid);if(!fields){fields=new SurfaceFields(device);state.fields.set(eid,fields);}
    const primary=state.primaryFields.get(view);
    if(primary&&primary.frame!==world.gpu.frame)throw Error('MAIN primary material field is not from this frame');
    const field=primary?.field??fields.begin(encoder,view.width,view.height,new Float32Array(staging.slice(offset+36,offset+52)));
    if(!primary)fields.appendAll(encoder,field,sourced(state,world.resource(PhaseGeometryCapture).views.get(view)??[],materialViews.get(eid)??[]));
    const rect=view.viewport?{...view.viewport}:{x:0,y:0,width:job.width,height:job.height};
    const camera=`camera-${view.camera}`;
    if(job.native)state.blit.snapshot(encoder,field.textures[4]!,job.native.createView(),job.source.format); // this pose's mesh
    job.comparison={...job.comparison,views:[...job.comparison.views,{camera,rect:{...rect},extent:[view.width,view.height],
      clipFromWorld:Array.from(clip),viewFromWorld:Array.from(matrix)}]};
    const sourceRevision=primary?.sourceRevision??state.parts.revision;
    const played=state.articulation.encode(encoder,field,job.width,job.height,rect,{paths:worldTasks,worldPaths,clipFromWorld:clip,light:keyLight(world),underdrawing:state.controller.underlay,labels:residentLabelGlyphs(collectNativeLabels(world,eid,clip,rect),glyphs)});
    // Rejection is awaited from publish after the host submit, never through
    // a private queue/fence. Attach a handler now to avoid unhandled failures.
    void played.catch(()=>{});
    job.records.push({sourceRevision,played,releaseField:fields.retain(field),camera,cameraEntity:eid,rect});
    }catch(error){job.error=error instanceof Error?error.message:String(error);job.state.error=job.error;fail(state,error);}
  }
  state.jobs=[...jobs.values()];
  for(const job of state.jobs){
    job.cpuEncodeMs=performance.now()-cpuStart;job.state.inFlight++;job.state.pending=true;
    const parts=stillParts.get(job.comparison.target);
    if(parts&&!job.error&&!state.parts.compiling){job.state.still={parts,world:StillWorld.snapshot(world),frame,serial:job.serial};(job.state.appearance??=new AppearanceHash(device)).watch(frame);}else job.state.still=undefined;
  }
}

/** Unit direction toward the scene's brightest directional light (its
 * GlobalTransform local +Z, the reverse of the engine's travel direction). */
function keyLight(world:World):number[]|undefined{
  const rotation=world.storage(GlobalTransform).rotation,lights=world.storage(DirectionalLight);let best:number[]|undefined,brightest=-Infinity;
  for(const eid of world.query([DirectionalLight,GlobalTransform])){
    const illuminance=lights.illuminance.get(eid);if(illuminance<=brightest)continue;brightest=illuminance;
    const x=rotation.x.get(eid),y=rotation.y.get(eid),z=rotation.z.get(eid),w=rotation.w.get(eid);
    const t=[-2*(x*z+w*y),-2*(y*z-w*x),-1+2*(x*x+y*y)],length=Math.hypot(t[0]!,t[1]!,t[2]!)||1;
    best=[-t[0]!/length,-t[1]!/length,-t[2]!/length];
  }
  return best;
}

/** The scene's own fog medium (engine `Fog`): extinction density
 * (density × (absorption + scattering)), height base and height falloff. The
 * thickest medium when a scene has several; absent when the scene is clear.
 * The drawing's atmosphere (D3) thins region tone with view distance by it. */
function sceneFog(world:World):number[]|undefined{
  const fog=world.storage(Fog);let best:number[]|undefined;
  for(const eid of world.query([Fog])){
    const extinction=fog.density.get(eid)*(fog.absorption.get(eid)+fog.scattering.get(eid));
    if(extinction<=0||(best&&extinction<=best[0]!))continue;
    best=[extinction,fog.heightBase.get(eid),fog.heightFalloff.get(eid)];
  }
  return best;
}

// perf-impl-120 EXAMPLES MANAGED PRESENTATION (changed-only canvas
// acquisition). Before BeginFrame acquires any canvas, MAIN/PresentationGate
// requests ONE ticket per canvas context only when what that canvas shows
// would change: a view MAIN does not replace (scene data, other canvases), a
// live-scene mode (ASCII off, mesh + underdrawing, overlay), no page or an
// error yet, a changed backing size / presentation mode, or a published page
// that is not the displayed one. Otherwise the canvas is not acquired, copied
// or presented (it keeps the page it shows, so exported text still equals the
// display); its original cameras, simulation and scene rendering continue on
// the engine's targetless stand-in, MAIN's jobs keep publishing there, and a
// new page earns the next ticket (no no-ticket deadlock). Stacked/viewport
// cameras share their canvas's one ticket; separate canvases own their own.
type CanvasPresentationView=View&{presentationTicket?:unknown;presentationTargetless?:boolean};
const presentedCanvas=new WeakMap<GPUCanvasContext,string>();
// perf-impl-125: the FENCED presentation ledger per controller (serials,
// request epochs, demands; presentation-ledger.ts, PhysicalFrame's mechanics).
const presentationLedgers=new WeakMap<object,PresentationLedger<GPUCanvasContext>>();
const presentationLedger=(controller:object)=>{let ledger=presentationLedgers.get(controller);if(!ledger){ledger=new PresentationLedger<GPUCanvasContext>();presentationLedgers.set(controller,ledger);}return ledger;};
// perf-impl-123: the key names WHAT the canvas shows (ASCII / underlay /
// overlay), not only its size and text mode, so returning from a live-scene
// mode re-presents the page instead of keeping the mesh on screen.
const canvasKey=(state:MainState,view:View)=>{const c=state.controller;return `${view.canvas!.width}x${view.canvas!.height}|${c.mode}|${c.paused}|${c.ascii}|${c.underlay}|${c.overlay}`;};
function canvasChange(state:MainState|undefined,view:View):string{
  if(!state)return 'starting';
  if(presentationLedger(state.controller).demanded)return 'demand';
  if(!displayView(view))return 'scene-view';
  const controller=state.controller;
  if(!controller.ascii||controller.underlay||controller.overlay)return 'live-scene';
  if(presentedCanvas.get(view.context!)!==canvasKey(state,view))return 'target';
  if(view.target===undefined)return 'unbound';
  const target=state.targets.get(view.target);
  if(!target||target.error)return 'first';
  // A targetless frame still flushes pending GPU work. Do not repeatedly
  // acquire/clear the canvas while awaiting the first page; an already-ready
  // page below must remain presentable even while its successor is pending.
  if(!target.resident&&!target.frame)return target.pending?'':'first';
  if(target.resident)return state.displayedSnapshots.get(view.target)!==target.resident?'page':'';
  return target.publication.frame!==controller.frames.get(view.target)?'page':'';
}
function presentationGate(world:World):void{
  const state=world.resource(stateKey).current,reasons=new Map<GPUCanvasContext,string>();
  if(state)for(const target of state.targets.values()){
    const immediate=state.controller.paused||!state.controller.ascii||state.controller.underlay||state.controller.overlay;
    const next=target.ready.take(world.gpu.frame,immediate);
    if(next){if(target.resident)state.retiredSnapshots.push(target.resident);target.resident=next;target.serial=next.serial;target.native=next.original;}
  }
  for(const view of world.resource(Views).values()){
    // A context without a canvas element is never MAIN-replaced ('scene-view'):
    // it gets its ticket every frame (it has no stand-in), as before management.
    const context=view.context;if(!context)continue;
    const reason=canvasChange(state,view);if(reason&&!reasons.has(context))reasons.set(context,reason);
  }
  for(const [context,reason]of reasons)requestCanvasPresentationTicket(world,context,reason);
}
function present(world:World,views:readonly View[]):void{
  const state=world.resource(stateKey).current;if(!state)return;const encoder=world.frameEncoder()!;
  // perf-impl-125: this encode's serial and request epoch. A canvas whose ticket
  // was honoured shows this frame's key, its targets' pages become displayed and
  // exported, and the demands up to this epoch resolve, ONLY when this
  // submission's frame fence fulfils (never at encode or submission).
  const ledger=presentationLedger(state.controller),{serial,epoch}=ledger.encode();
  const acknowledged:[GPUCanvasContext,string][]=[];
  for(const view of views)if(view.context&&view.canvas&&(view as CanvasPresentationView).presentationTicket)acknowledged.push([view.context,canvasKey(state,view)]);
  const seen=new Set<number>();
  const submittedFrames:[number,MainTextFrame][]=[];
  const submittedResident:[number,ResidentMainSnapshot][]=[];
  for(const view of views){
    if(!displayView(view)||view.target===undefined||seen.has(view.target)||!view.surfaceTexture||!view.surfaceView||!state.controller.ascii&&!state.controller.paused)continue;
    seen.add(view.target);const target=state.targets.get(view.target);
    // The finished appearance (before the page is drawn on it) of the frames
    // a still decision can need: the job's own frame and every other
    // non-pending frame (a change is confirmed by frames N, N+2, N+4).
    if(target?.appearance&&(target.appearance.watched?.frame===world.gpu.frame||!target.pending&&((world.gpu.frame-(target.appearance.watched?.frame??0))&1)===0))target.appearance.encode(encoder,view.surfaceTexture,world.gpu.frame);
    // perf-impl-120: not acquired this frame (the engine stand-in): the canvas
    // keeps the page it shows; nothing is rasterized, copied or exported.
    if((view as CanvasPresentationView).presentationTargetless)continue;
    if(!target||target.error||!target.resident&&!target.frame){
      if(state.controller.ascii&&!state.controller.underlay&&!state.controller.overlay){
        const paper=encoder.beginRenderPass({label:'MAIN awaiting first text publication',colorAttachments:[{view:view.surfaceView,loadOp:'clear',storeOp:'store',clearValue:[1,1,1,1]}]});paper.end();
      }
      continue;
    }
    if(!state.controller.ascii){if(target.native)state.blit.snapshot(encoder,target.native,view.surfaceView,view.surfaceTexture.format);if(target.publication.frame)submittedFrames.push([view.target,target.publication.frame]);continue;}
    // Rasterize the exact exported page at its native dimensions, then present
    // it nearest-neighbour. During a resolution change the old coherent pair
    // remains visible until the new same-pose publication is ready.
    const width=target.resident?.width??target.frame!.width,height=target.resident?.height??target.frame!.height;
    const scaled=width!==view.surfaceTexture.width||height!==view.surfaceTexture.height;
    if(scaled&&(!target.scaledPage||target.scaledPage.width!==width||target.scaledPage.height!==height||target.scaledPage.format!==view.surfaceTexture.format)){
      target.scaledPage?.destroy();target.scaledPage=world.gpu.device!.createTexture({label:'MAIN native text before nearest presentation',size:[width,height],format:view.surfaceTexture.format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});
    }
    const destination=scaled?target.scaledPage!.createView():view.surfaceView;
    if(state.controller.underlay){
      const snapshot=target.resident;
      if(snapshot?.results.every(result=>result.resident?.underdrawing)){
        for(let i=snapshot.results.length-1;i>=0;i--)state.blit.snapshot(encoder,snapshot.results[i]!.resident!.underdrawing!,destination,view.surfaceTexture.format,snapshot.comparison.views[i]!.rect);
        if(scaled)state.blit.snapshot(encoder,target.scaledPage!,view.surfaceView,view.surfaceTexture.format);
        submittedResident.push([view.target,snapshot]);
      }
      continue;
    }
    const overlay=!!(target.native&&state.controller.overlay);
    if(overlay)state.blit.snapshot(encoder,target.native!,destination,view.surfaceTexture.format);
    if(target.resident){
      target.publication.encodeGpu(encoder,target.resident.results.map(result=>result.resident!.tape),overlay?target.native!.createView():undefined,destination,view.surfaceTexture.format,width,height,true,false,overlay);
      submittedResident.push([view.target,target.resident]);
    }
    if(scaled)state.blit.snapshot(encoder,target.scaledPage!,view.surfaceView,view.surfaceTexture.format);
    if(target.publication.frame)submittedFrames.push([view.target,target.publication.frame]);
  }
  // A candidate can be retired by a newer publication before this submission's
  // fence settles. Keep every such candidate alive through the owning fence,
  // not only snapshots that have already become DISPLAYED. The ledger's lease
  // is identity-refcounted so two pending submissions may share one snapshot.
  const releaseRetired=(snapshot:ResidentMainSnapshot):void=>{
    const displayed=new Set(state.displayedSnapshots.values());
    if(displayed.has(snapshot)||ledger.isSnapshotRetained(snapshot))return;
    const index=state.retiredSnapshots.indexOf(snapshot);if(index<0)return;
    state.retiredSnapshots.splice(index,1);
    releaseSnapshot(snapshot);
  };
  const snapshotLease=ledger.retainSnapshots(submittedResident.map(([,snapshot])=>snapshot),releaseRetired);
  const jobs=state.jobs;state.jobs=[];
  // A stacked target can be removed from `jobs` after an earlier camera has
  // already recorded commands. Register each abandoned target once; its
  // resources stay in the state ledger until this submission's fence settles.
  const abandoned=[...state.abandonedJobs].filter(job=>!job.retirementRegistered);
  for(const job of abandoned)job.retirementRegistered=true;
  world.onFrameSubmit(()=>{
    // perf-impl-125: publication waits for THIS submission's fence; a rejected
    // fence publishes nothing (the prior page stays displayed and exported,
    // demands stay pending), and an older fence never overwrites a newer serial.
    const commit=():void=>{
      if(state.disposed)return;
      for(const [context,key]of acknowledged)if(ledger.commitCanvas(context,serial))presentedCanvas.set(context,key);
      for(const [id,frame]of submittedFrames)if(ledger.commitTarget(id,serial))state.controller.frames.set(id,frame);
      for(const [id,snapshot]of submittedResident)if(ledger.commitTarget(id,serial)){state.displayedSnapshots.set(id,snapshot);state.controller.residentFrames.set(id,residentFrameState(snapshot));state.controller.frames.delete(id);}
      if(acknowledged.length)ledger.answer(epoch);
      if(state.status)publishFrameState(state.controller,state.status,state.notice);
    };
    const releaseRetiredSnapshots=():void=>{
      const displayed=new Set(state.displayedSnapshots.values()),kept:ResidentMainSnapshot[]=[];
      for(const snapshot of state.retiredSnapshots.splice(0)){
        if(displayed.has(snapshot)||ledger.isSnapshotRetained(snapshot)){kept.push(snapshot);continue;}
        releaseSnapshot(snapshot);
      }
      state.retiredSnapshots.push(...kept);
    };
    const settle=(accepted:boolean):void=>{
      try{if(accepted&&!state.disposed)commit();}
      finally{snapshotLease.release();releaseRetiredSnapshots();}
    };
    const fence=world.frameFence;
    const retire=(job:TargetJob):void=>{state.abandonedJobs.delete(job);retireSkippedTarget(job);};
    if(fence)void fence.then(()=>settle(true),()=>settle(false));else settle(true);
    scheduleSkippedTargetRetirement(abandoned,fence,retire);
    state.articulation.submitted();
    // Resource bookkeeping stays at submission, but a retired snapshot that is
    // still DISPLAYED or owned by a pending fence is released later.
    releaseRetiredSnapshots();
    state.fields.forEach(field=>field.submitted());state.targets.forEach(t=>{t.publication.submitted();t.appearance?.submitted();});
    for(const job of jobs)void publish(state,job).catch(error=>fail(state,error));
    if(state.controller.paused&&[...state.targets.values()].every(target=>!target.pending&&!!(target.resident||target.frame||target.error||state.controller.errors.length)))state.pauseLatched=true;
  });
}

async function publish(state:MainState,job:TargetJob):Promise<void>{
  try{
    if(job.error)throw Error(job.error);
    await publishRetained(state,job);
  }catch(error){
    job.native?.destroy();
    // Disposing an embedded World destroys its GPU device and cancels pending
    // mapAsync calls. Retire that job; never report its cancellation as a live
    // replacement World's renderer failure. Real errors while alive still fail.
    if(!state.disposed)throw error;
  }
  finally{for(const record of job.records){record.releaseField?.();record.releaseField=undefined;}job.state.inFlight--;job.state.pending=job.state.inFlight>0;}
}

/** Compact native-tape publication only. The source graph, visibility,
 * run construction, rank and grammar playback have already run on the GPU. */
async function publishRetained(state:MainState,job:TargetJob):Promise<void>{
 const results=await Promise.all(job.records.map(record=>record.played));
 if(state.disposed||job.serial<=job.state.serial||job.state.width!==job.width||job.state.height!==job.height){for(const result of results)result.resident?.release();job.native?.destroy();return;}
 if(results.some(result=>!result.resident))throw Error('Compiled frame has no sealed resident publication');
 const snapshot:ResidentMainSnapshot={results,width:job.width,height:job.height,serial:job.serial,engineFrame:job.engineFrame,
  sourceRevision:Math.min(...job.records.map(record=>record.sourceRevision)),mode:job.mode,cpuEncodeMs:job.cpuEncodeMs??0,comparison:job.comparison,original:job.native};
 job.state.ready.push(snapshot);job.state.error=undefined;
}

/** Install in the existing App's plugins. The original world, simulation,
 * cameras, controls and native effects continue to run once. */
export function mainRenderer(options:{ascii?:boolean;rows?:number}={}):Plugin{
  return {name:'Shallot MAIN',gpu:{features:['indirect-first-instance'],preferredLimits:{maxStorageBuffersPerShaderStage:16},limits:{maxColorAttachmentBytesPerSample:SURFACE_FACE_ATTACHMENT_BYTES}},dependencies:[StandardRenderingPlugin,MeshRenderPlugin],
    systems:[{name:'MAIN/CellMatrix',group:'draw',first:true,before:[PrepareViewsSystem],update(world){
      const state=world.resource(stateKey).current;if(!state)return;
      state.parts.publishReady();state.matrix.apply(world);
    }},
      // perf-impl-120: views bound and sized, before any canvas acquisition.
      {name:'MAIN/PresentationGate',group:'draw',first:true,after:[PrepareViewsSystem],before:[BeginFrameSystem],update:presentationGate},
      {name:'MAIN/Geometry',group:'draw',after:[MainPassSystem],before:[TonemappingSystem],update:build}],
    async warm(world,onProgress){
      const device=world.gpu.device!;
      const startupNotice=createFrameStateNotice(document.body,applyMobileUiAppearance),startupSince=Date.now();
      let startupDisposed=false,startupFailed=false,startupHandedOff=false;
      let startupTimer:ReturnType<typeof setInterval>|undefined,statusTimer:ReturnType<typeof setInterval>|undefined,display:HTMLDetailsElement|undefined;
      const startupAbort=new AbortController();
      let lastStartupStage:string|undefined;
      const startupStage=(stage?:string)=>{const name=stage?.trim();if(name)lastStartupStage=name;return lastStartupStage?`Preparing MAIN GPU program ${lastStartupStage}`:'Preparing MAIN GPU programs';};
      const stopStartupRefresh=()=>{if(startupTimer!==undefined){clearInterval(startupTimer);startupTimer=undefined;}};
      const stopStatusRefresh=()=>{if(statusTimer!==undefined){clearInterval(statusTimer);statusTimer=undefined;}};
      const disposeControls=()=>{stopStartupRefresh();stopStatusRefresh();display?.remove();if(!startupFailed)disposeFrameState(startupNotice);};
      const publishStartup=(stage?:string)=>{if(!startupDisposed&&!startupHandedOff)publishFrameStateNotice(startupNotice,{state:'PENDING',stage:startupStage(stage),startedAt:startupSince});};
      const publishStartupError=(error:unknown)=>{if(startupDisposed){disposeControls();return;}startupFailed=true;disposeControls();publishFrameStateNotice(startupNotice,{state:'ERROR',error});};
      // Keep the pre-init notice through a failed plugin hook so the engine's
      // world cleanup cannot turn a real initialization error back into a
      // blank/loading page. A normal disposal still removes this owner.
      world.onDispose(()=>{startupDisposed=true;startupAbort.abort(Error('MAIN world retired during GPU preparation'));if(startupFailed||!startupHandedOff)disposeControls();});
      publishStartup();
      startupTimer=setInterval(()=>publishStartup(),250);
      try{
      const matrix=cellMatrix(world);
      // An application's presentation default applies before GPU preparation
      // and the first page. Explicit URL Rows (including Auto) still wins.
      if(options.rows!==undefined&&!new URL(location.href).searchParams.has('rows'))matrix.rows=options.rows;
      const parts=PartSources.of(device);
      const state:MainState={matrix,displayedSnapshots:new Map(),retiredSnapshots:[],world:++nextWorld,articulation:new Articulation(device,glyphs,parts),parts,primaryFields:new WeakMap(),fields:new Map(),blit:new TextureBlit(device),targets:new Map(),jobs:[],abandonedJobs:new Set(),controller:{ascii:options.ascii??true,overlay:new URL(location.href).searchParams.get('overlay')==='1',mode:'text',pendingSince:startupSince,get rows(){return matrix.rows;},set rows(rows){if(rows!==undefined&&(!Number.isInteger(rows)||rows<1||rows>matrix.maxRows))throw Error(`Rows must be an integer from 1 to ${matrix.maxRows}`);matrix.rows=rows;},get pending(){const published=this.frames.size>0||this.residentFrames.size>0;return !state.disposed&&(!published||this.paused&&(!state.pauseLatched||this.ascii&&[...state.targets.values()].some(target=>target.resident&&target.resident.sourceRevision!==state.parts.revision))||[...state.targets.values()].some(target=>target.pending||target.ready.size>0)||state.parts.compiling>0||!!state.worldPathsPreparation&&!state.articulation.worldPathsReady);},get pendingStage(){if(state.worldPathsPreparation&&!state.articulation.worldPathsReady)return 'Compiling world paths';if([...state.targets.values()].some(target=>target.pending||target.ready.size>0))return 'Publishing text frame';if(state.parts.compiling)return 'Compiling part graphs';return undefined;},underlay:new URL(location.href).searchParams.get('underdrawing')==='1',paused:false,pause(paused){if(paused===this.paused)return;state.pauseLatched=false;this.paused=paused;if(paused)world.pause();else world.resume();},frames:new Map(),residentFrames:new Map(),async exportText(){const entries=[...state.displayedSnapshots];if(!entries.length)return [...this.frames.values()];return Promise.all(entries.map(async([target,snapshot])=>{const frame={...await exportResidentFrame(snapshot),comparison:snapshot.comparison};if(state.displayedSnapshots.get(target)===snapshot)this.frames.set(target,frame);return frame;}));},requestPresentation(){return presentationLedger(this).demand();},errors:[]},serial:0,disposed:false,pauseLatched:false};
      world.resource(stateKey).current=state;
      // perf-impl-125: a demand pending at disposal rejects; no late fence publishes.
      world.onDispose(()=>presentationLedger(state.controller).dispose());
      // Register lifetime cleanup BEFORE awaiting driver compilation: an
      // initialization failure or retired world cannot strand its resources.
      world.onDispose(()=>{state.disposed=true;for(const job of [...state.abandonedJobs])if(!job.retirementSubmitted&&!job.retired){state.abandonedJobs.delete(job);retireSkippedTarget(job);}state.articulation.dispose();disposeControls?.();state.fields.forEach(field=>field.dispose());state.targets.forEach(t=>{t.ready.dispose();t.publication.dispose();t.appearance?.dispose();t.native?.destroy();t.scaledPage?.destroy();});});
      await state.articulation.prepare(entry=>publishStartup(entry));
      if(startupDisposed||state.disposed)throw startupAbort.signal.reason??Error('MAIN world retired during GPU preparation');
      onProgress?.(1);
      world.resource(PhaseGeometryCapture).enabled=true;world.resource(PhaseGeometryCapture).includeStandard=true;
      const capture=world.resource(PhaseGeometryCapture);
      const primarySelected=()=>state.controller.ascii&&!state.controller.underlay&&!state.controller.overlay;
      capture.isPrimary=primarySelected;
      const primary=(world:World,view:View,eid:number)=>{
        state.primaryFields.delete(view);
        if(!displayView(view)||!primarySelected())return;
        return ()=>primaryAppearance(world,view,eid,state);
      };
      capture.primary=primary;
      world.onDispose(()=>{if(capture.primary===primary)capture.primary=undefined;if(capture.isPrimary===primarySelected)capture.isPrimary=undefined;});
      world.resource(DepthPrepassRequests).push((_world,_eid,view)=>displayView(view));world.resource(FinalPresentationPasses).push(present);
      (globalThis as typeof globalThis&{__shallotMain?:MainRendererController}).__shallotMain=state.controller;
      const controls=document.createElement('div');controls.setAttribute('aria-label','Display controls');
      const touchDisplay=supportsTouchControls();display=document.createElement('details');const summary=document.createElement('summary');
      display.setAttribute('aria-label','Renderer comparison');
      display.open=!touchDisplay;summary.textContent='Display';
      display.style.cssText='position:fixed;left:max(8px,env(safe-area-inset-left));top:max(72px,calc(env(safe-area-inset-top) + 56px));max-width:calc(100vw - 16px);box-sizing:border-box;z-index:10000;background:#fff;color:#000;border:2px solid #000;border-radius:0';
      applyMobileUiAppearance(display);
      summary.style.cssText='min-height:44px;padding:0 10px;display:flex;align-items:center;gap:10px;cursor:pointer;box-sizing:border-box';
      controls.style.cssText='padding:8px 10px;display:flex;flex-wrap:wrap;gap:12px;align-items:center;max-height:calc(100dvh - 100px);overflow:auto;box-sizing:border-box';
      display.append(summary,controls);
      const label=document.createElement('label'),toggle=document.createElement('input');toggle.type='checkbox';toggle.checked=state.controller.ascii;
      toggle.addEventListener('change',()=>{state.controller.ascii=toggle.checked;});label.append(toggle,' ASCII');
      const diagnosticLabel=document.createElement('label'),diagnostic=document.createElement('input');diagnostic.type='checkbox';diagnostic.checked=state.controller.underlay;diagnostic.addEventListener('change',()=>{state.controller.underlay=diagnostic.checked;});diagnosticLabel.append(diagnostic,' Underdrawing');
      const pauseLabel=document.createElement('label'),pause=document.createElement('input');pause.type='checkbox';pause.addEventListener('change',()=>state.controller.pause(pause.checked));pauseLabel.append(pause,' Pause comparison');
      const rowsLabel=matrix.control();
      state.controller.underlay=new URL(location.href).searchParams.get('underdrawing')==='1';diagnostic.checked=state.controller.underlay;
      const status=document.createElement('span');status.setAttribute('role','status');state.status=status;
      const notice=startupNotice;state.notice=notice;
      publishFrameState(state.controller,status,notice);
      statusTimer=setInterval(()=>{toggle.checked=state.controller.ascii;diagnostic.checked=state.controller.underlay;pause.checked=state.controller.paused;mode.value=state.controller.mode;publishFrameState(state.controller,status,notice);},250);
      const mode=document.createElement('select');mode.setAttribute('aria-label','Text presentation');
      for(const [value,label]of [['text','Text keyframes + moving runs'],['floating','Floating runs']]){const option=document.createElement('option');option.value=value!;option.textContent=label!;mode.append(option);}
      mode.addEventListener('change',()=>{state.controller.mode=mode.value as PresentationMode;});
      const exportButton=document.createElement('button');exportButton.textContent='Export text';
      exportButton.addEventListener('click',async()=>{
        exportButton.disabled=true;
        try{for(const frame of await state.controller.exportText()){const target=frame.comparison.target,exact=frame.presentation?.kind==='exact_text'&&frame.page_shift_px.every(value=>value===0),blob=new Blob([exact?plainText(frame,frame.nativeRows)+'\n':JSON.stringify(frame,null,2)+'\n'],{type:exact?'text/plain;charset=utf-8':'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`shallot-${target}-${frame.frame}.${exact?'txt':'json'}`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}}
        catch(error){fail(state,error);}finally{exportButton.disabled=false;}
      });controls.append(label,diagnosticLabel,pauseLabel,rowsLabel,mode,exportButton);summary.append(status);
      status.style.cssText='font-size:11px;max-width:min(65vw,600px);white-space:normal';
      if(touchDisplay){
        for(const input of controls.querySelectorAll<HTMLElement>('input,select,button'))Object.assign(input.style,{minHeight:'44px',fontSize:'16px'});
        for(const label of controls.querySelectorAll<HTMLElement>('label'))Object.assign(label.style,{display:'inline-flex',alignItems:'center',minHeight:'44px'});
      }
      document.body.append(display);
      stopStartupRefresh();
      startupHandedOff=true;
      }catch(error){publishStartupError(error);throw error;}
    },
  };
}
