type SpatialBounds=[number,number,number,number,number,number];
export const GPU_INDEXED_VOXEL_POSED_AABB='gpu-indexed-voxel-posed-aabb-v1' as const;
export interface EngineGpuIndexedPosedBound {readonly bounds:SpatialBounds;readonly revision:number}
type NativeGpuIndexedSource={readonly generation?:number;readonly poseContent?:{readonly sourceGeneration?:number;readonly revision?:number};readonly posedBounds?:{readonly kind?:string;readonly sourceGeneration?:number;readonly poseRevision?:number;readonly bounds?:ArrayLike<number>}};
/** Consume the producer certificate attached to the live Mesh metadata. */
export function resolveGpuIndexedPosedBound(native:unknown):EngineGpuIndexedPosedBound|undefined{
 const source=(native as {readonly gpuIndexedSource?:NativeGpuIndexedSource}|undefined)?.gpuIndexedSource,posed=source?.posedBounds,revision=source?.poseContent?.revision;
 if(!source||!posed||source.generation===undefined||revision===undefined||posed.kind!==GPU_INDEXED_VOXEL_POSED_AABB||!Number.isSafeInteger(source.generation)||source.generation<0||!Number.isSafeInteger(source.poseContent?.sourceGeneration)||source.poseContent?.sourceGeneration!==source.generation||!Number.isSafeInteger(revision)||revision<0||posed.sourceGeneration!==source.generation||posed.poseRevision!==revision||!posed.bounds||posed.bounds.length<6)return;
 const bounds=Array.from({length:6},(_,index)=>Number(posed.bounds![index]));
 if(!bounds.every(Number.isFinite)||bounds[0]!>bounds[3]!||bounds[1]!>bounds[4]!||bounds[2]!>bounds[5]!)return;
 return {bounds:bounds as SpatialBounds,revision};
}
