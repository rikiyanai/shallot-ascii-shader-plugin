/** Optional adapter limits improve a capable device without excluding a
 * default-limit or externally supplied device. Required limits stay binding. */
import {readFile,writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';
const marker='/* MAIN_PREFERRED_GPU_LIMITS */';
function once(source,from,to){
 if(source.split(from).length!==2)throw Error('MAIN preferred GPU limit anchor changed: '+from);
 return source.replace(from,to);
}
export function transformPreferredGpuLimits(source){
 if(source.includes(marker))return source;
 source=once(source,'    readonly preferredFeatures?: readonly GPUFeatureName[];',`    readonly preferredFeatures?: readonly GPUFeatureName[];
    ${marker}
    /** Best-effort limits, clamped to the adapter; never required of an external device. */
    readonly preferredLimits?: Readonly<Partial<GPUSupportedLimits>>;`);
 source=once(source,'function mergeLimits(requirements: readonly NamedGpuRequirements[]): Record<string, number> {','function mergeLimits(requirements: readonly NamedGpuRequirements[], available: GPUSupportedLimits): Record<string, number> {');
 source=once(source,'    const limits: Record<string, number> = {};\n    for (const requirement of requirements) {',`    const limits: Record<string, number> = {};
    for (const requirement of requirements) {
        for (const [name, value] of Object.entries(requirement.preferredLimits ?? {})) {
            const supported = Number(available[name as keyof GPUSupportedLimits]);
            const desired = Number(value);
            if (!Number.isFinite(supported) || !Number.isFinite(desired) || desired <= 0) continue;
            const alignment = isAlignmentLimit(name);
            const requested = alignment ? Math.max(supported, desired) : Math.min(supported, desired);
            const current = limits[name];
            limits[name] = current === undefined ? requested : alignment ? Math.min(current, requested) : Math.max(current, requested);
        }
    }
    for (const requirement of requirements) {`);
 return once(source,'const requiredLimits = mergeLimits(requirements);','const requiredLimits = mergeLimits(requirements, adapter.limits);');
}
export async function applyPreferredGpuLimits(engine){
 const path=resolve(engine,'src/engine/runtime/gpu.ts'),source=await readFile(path,'utf8');
 const transformed=transformPreferredGpuLimits(source);
 if(transformed!==source)await writeFile(path,transformed);
}
