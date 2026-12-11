/**
 * Generic GPU-indexed-source metadata seam for the isolated Shallot engine.
 *
 * This transform does not choose a scene, allocate a CPU mesh, or change an
 * imported producer. It only makes an explicitly attached producer contract
 * survive Mesh registration and the existing material-geometry visitor. Run
 * it after apply.mjs, because apply.mjs owns the visitor's main suffix.
 */
import {readFile,writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';

export const GPU_INDEXED_SOURCE_PRODUCER_MARKER='/* TRUEFF_MAIN_GPU_INDEXED_SOURCE_PRODUCER_0103 */';
export const GPU_INDEXED_SOURCE_METADATA_TYPE=`{
        apiVersion: 2;
        sourceId: string;
        revision: number;
        generation: number;
        topologyKey: string;
        contentRevision: number;
        topology: {
            indexPattern?: "independent-quads";
            indexFormat: "uint32";
            indexCapacity: number;
            vertexCapacity: number;
            indices: GPUBufferBinding;
            vertices: GPUBufferBinding;
            vertexFormat?: "cell-corners";
        };
        liveIndexCount: GPUBufferBinding;
        registrationIndexCount?: number;
        constructionKind?: "terrain" | "planar" | "rounded" | "path-led" | "far-strip" | "paper";
        posedNormalClass?: "face-constant";
        edgeContactClass?: "posed-coincident";
        parts?: { kind: "closed-cells"; extent: readonly [number, number, number]; cellCodes: GPUBufferBinding };
        restCellChart?: { kind: "voxel-rest-cell-chart"; sourceGeneration: number; cornerOrder: "shallot-voxel-quad-v1"; extent: readonly [number, number, number]; vertexCellCodes: GPUBufferBinding; restOrigin?: readonly [number, number, number]; restScope?: number; occupancy?: { kind: "voxel-column-occupancy-v1"; columns: GPUBufferBinding; halo?: readonly [number, number]; heightfield?: "prefix-height-v1" } };
        poseContent?: {
            kind: "voxel-terrain-material";
            sourceGeneration: number;
            revision: number;
            vertexRevision: number;
            instanceTransform: readonly [number, number, number, number, number, number, number, number, number, number];
            materialParameters: readonly [number, number];
        };
    }`;
export const GPU_INDEXED_SOURCE_VOXEL_MARKER='/* TRUEFF_MAIN_GPU_INDEXED_SOURCE_VOXEL_0103 */';
export const GPU_INDEXED_SOURCE_MESHER_MARKER='/* TRUEFF_MAIN_GPU_INDEXED_SOURCE_MESHER_0103 */';
export const GPU_INDEXED_SOURCE_POOL_MARKER='/* TRUEFF_MAIN_GPU_INDEXED_SOURCE_POOL_0103 */';

function once(text,from,to,label){
 const matches=text.split(from).length-1;
 if(matches!==1)throw Error(`MAIN GPU indexed source anchor ${label} expected once, found ${matches}`);
 return text.replace(from,to);
}

/** Pure text transform used by setup and by the CPU fixture test. */
export function transformGpuIndexedSourceSources({mesh,forward}){
 const upgrade=t=>t.replace('apiVersion: 1;','apiVersion: 2;')
  .replace('        topologyKey: string;\n        topology:', '        topologyKey: string;\n        contentRevision: number;\n        topology:')
  .replace('            indices: GPUBufferBinding;\n        };','            indices: GPUBufferBinding;\n            vertices: GPUBufferBinding;\n            vertexFormat?: "cell-corners";\n        };')
  .replace('            vertices: GPUBufferBinding;\n        };','            vertices: GPUBufferBinding;\n            vertexFormat?: "cell-corners";\n        };');
 mesh=upgrade(mesh);forward=upgrade(forward);
 const meshMarker=GPU_INDEXED_SOURCE_PRODUCER_MARKER.replace(' */',' mesh */');
 const forwardMarker=GPU_INDEXED_SOURCE_PRODUCER_MARKER.replace(' */',' forward */');
 const legacyMeshMarker=`${GPU_INDEXED_SOURCE_PRODUCER_MARKER} mesh`;
 const legacyForwardMarker=`${GPU_INDEXED_SOURCE_PRODUCER_MARKER} forward`;
 if(mesh.includes(legacyMeshMarker))mesh=once(mesh,legacyMeshMarker,meshMarker,'Mesh marker comment');
 if(forward.includes(legacyForwardMarker))forward=once(forward,legacyForwardMarker,forwardMarker,'visitor marker comment');
 if(!mesh.includes(meshMarker)){
  const anchor='    /** the 8 B/vertex position-only stream';
  mesh=once(mesh,anchor,`    ${meshMarker}\n    /** Optional producer-owned indexed topology. The producer's live count\n     * binding is authoritative; this field carries no CPU positions. */\n    gpuIndexedSource?: ${GPU_INDEXED_SOURCE_METADATA_TYPE};\n${anchor}`,'Mesh metadata');
 }
 if(!forward.includes(forwardMarker)){
  const declarations=forward.split('\n').filter(line=>line.includes('    sourceGeometry?:')&&line.includes('Float32Array'));
  if(declarations.length!==1)throw Error(`MAIN GPU indexed source visitor declaration expected once, found ${declarations.length}`);
  const declaration=declarations[0];
  forward=once(forward,declaration,`${forwardMarker}\n${declaration}\n    /** Generic GPU source metadata attached by the registered producer. */\n    gpuIndexedSource?: ${GPU_INDEXED_SOURCE_METADATA_TYPE};`,'visitor metadata');
  const publication='            sourceGeometry: world.resource(Meshes).get(item.draw.mesh)!.sourceGeometry,';
  forward=once(forward,publication,`${publication}\n            gpuIndexedSource: world.resource(Meshes).get(item.draw.mesh)!.gpuIndexedSource,`,'visitor publication');
 }
 // Existing installations already carry the metadata marker. Upgrade that
 // declaration too; setup must not depend on deleting the isolated engine.
 const kind='        constructionKind?: "terrain" | "planar" | "rounded" | "path-led" | "far-strip" | "paper";';
 if(!mesh.includes('posedNormalClass?:'))mesh=once(mesh,kind,kind+'\n        posedNormalClass?: "face-constant";','Mesh posed-normal fact');
 if(!forward.includes('posedNormalClass?:'))forward=once(forward,kind,kind+'\n        posedNormalClass?: "face-constant";','visitor posed-normal fact');
 if(!mesh.includes('edgeContactClass?:'))mesh=once(mesh,kind,kind+'\n        edgeContactClass?: "posed-coincident";','Mesh edge-contact authority');
 if(!forward.includes('edgeContactClass?:'))forward=once(forward,kind,kind+'\n        edgeContactClass?: "posed-coincident";','visitor edge-contact authority');
 const parts='\n        parts?: { kind: "closed-cells"; extent: readonly [number, number, number]; cellCodes: GPUBufferBinding };';
 if(!mesh.includes('parts?: { kind: "closed-cells"'))mesh=once(mesh,kind,kind+parts,'Mesh construction parts');
 if(!forward.includes('parts?: { kind: "closed-cells"'))forward=once(forward,kind,kind+parts,'visitor construction parts');
 const restCellChart='        restCellChart?: { kind: "voxel-rest-cell-chart"; sourceGeneration: number; cornerOrder: "shallot-voxel-quad-v1"; extent: readonly [number, number, number]; vertexCellCodes: GPUBufferBinding; restOrigin?: readonly [number, number, number]; restScope?: number; occupancy?: { kind: "voxel-column-occupancy-v1"; columns: GPUBufferBinding; halo?: readonly [number, number]; heightfield?: "prefix-height-v1" } };';
 const haloOnlyRestCellChart=restCellChart.replace('; heightfield?: "prefix-height-v1"','');
 const previousRestCellChart=restCellChart.replace('; restOrigin?: readonly [number, number, number]; restScope?: number','');
 const previousHaloOnlyRestCellChart=previousRestCellChart.replace('; heightfield?: "prefix-height-v1"','');
 const noHaloRestCellChart='        restCellChart?: { kind: "voxel-rest-cell-chart"; sourceGeneration: number; cornerOrder: "shallot-voxel-quad-v1"; extent: readonly [number, number, number]; vertexCellCodes: GPUBufferBinding; occupancy?: { kind: "voxel-column-occupancy-v1"; columns: GPUBufferBinding } };';
 const legacyRestCellChart='        restCellChart?: { kind: "voxel-rest-cell-chart"; sourceGeneration: number; extent: readonly [number, number, number]; vertexCellCodes: GPUBufferBinding };';
 const noOccupancyRestCellChart='        restCellChart?: { kind: "voxel-rest-cell-chart"; sourceGeneration: number; cornerOrder: "shallot-voxel-quad-v1"; extent: readonly [number, number, number]; vertexCellCodes: GPUBufferBinding };';
 const upgradeRestCellChart=(text,label)=>{
  const declarations=text.split('\n').filter(line=>line.includes('restCellChart?:'));
  if(declarations.length===0)return once(text,parts,parts+'\n'+restCellChart,label);
  if(declarations.length!==1)throw Error(`MAIN GPU indexed source ${label} expected one rest-cell chart declaration, found ${declarations.length}`);
  const declaration=declarations[0];
  if(declaration===restCellChart)return text;
  if(declaration===previousRestCellChart||declaration===previousHaloOnlyRestCellChart)return once(text,declaration,restCellChart,label+' source rest-grid identity');
  if(declaration===haloOnlyRestCellChart)return once(text,declaration,restCellChart,label+' prefix-height certificate');
  if(declaration===noHaloRestCellChart)return once(text,declaration,restCellChart,label+' occupancy schema without halo');
  if(declaration===legacyRestCellChart)return once(text,declaration,restCellChart,label+' legacy schema');
  if(declaration===noOccupancyRestCellChart)return once(text,declaration,restCellChart,label+' no-occupancy schema');
  throw Error(`MAIN GPU indexed source ${label} has an unexpected rest-cell chart declaration`);
 };
 mesh=upgradeRestCellChart(mesh,'Mesh rest-cell chart');
 forward=upgradeRestCellChart(forward,'visitor rest-cell chart');
 const poseContent='\n        poseContent?: { kind: "voxel-terrain-material"; sourceGeneration: number; revision: number; vertexRevision: number; instanceTransform: readonly [number, number, number, number, number, number, number, number, number, number]; materialParameters: readonly [number, number] };';
 if(!mesh.includes('poseContent?:'))mesh=once(mesh,parts,parts+poseContent,'Mesh pose-content certificate');
 if(!forward.includes('poseContent?:'))forward=once(forward,parts,parts+poseContent,'visitor pose-content certificate');
 return {mesh,forward};
}

/** Apply the transform to a pinned engine installation. This is intentionally
 * separate from apply.mjs so the root-owned main patch can choose ordering and
 * preserve its own visitor hunks. */
export async function applyGpuIndexedSourceProducer(engine){
 const version=JSON.parse(await readFile(resolve(engine,'package.json'),'utf8')).version;
 if(version!=='0.10.5')throw Error(`MAIN GPU indexed source producer requires Shallot 0.10.5, received ${version}`);
 const meshPath=resolve(engine,'src/core/mesh/mesh.ts');
 const forwardPath=resolve(engine,'src/standard/rendering/forward.ts');
 const [mesh,forward]=await Promise.all([readFile(meshPath,'utf8'),readFile(forwardPath,'utf8')]);
 const transformed=transformGpuIndexedSourceSources({mesh,forward});
 if(transformed.mesh!==mesh)await writeFile(meshPath,transformed.mesh);
 if(transformed.forward!==forward)await writeFile(forwardPath,transformed.forward);
 return transformed;
}
