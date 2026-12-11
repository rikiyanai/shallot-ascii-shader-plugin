/** perf-impl-186: under default MAIN (the primary producer owns a canvas view)
 * no post-main original-beauty image pass is scheduled for that view. The MAIN
 * page clears and covers the final target (publication.ts, non-overlay ASCII).
 * - tonemapping's camera loop: the tonemap itself plus its EffectPasses
 *   before/after chain (bloom, effect stack register there);
 * - outline: encodes its own mask/distance/composite passes per camera.
 * Kept: depth prepass, shadows, SSAO, fog and sky (before the main pass): the
 * replayed field shading (plugin fieldInputs) reads them for tone.
 * Pure text transforms; apply.mjs reads and writes the engine files. */
export const PRIMARY_IMAGE_MARKER='/* TRUEFF_MAIN_PRIMARY_IMAGE_0117 */';
function once(text,from,to,label){if(text.split(from).length!==2)throw Error('MAIN primary image: '+label+' changed');return text.replace(from,to);}
export function transformPrimaryImageTonemapping(tonemap){
 if(tonemap.includes(PRIMARY_IMAGE_MARKER))return tonemap;
 tonemap=once(tonemap,'            if (!view?.present || !view.framebuffer || world.has(eid, CustomPresentation)) continue;',
  '            if (!view?.present || !view.framebuffer || world.has(eid, CustomPresentation) || primaryOwnsView(world, view)) continue;','tonemapping camera loop');
 return `${PRIMARY_IMAGE_MARKER}\nimport { primaryOwnsView } from "./phase-geometry";\n`+tonemap;
}
export function transformPrimaryImageOutline(outline){
 if(outline.includes(PRIMARY_IMAGE_MARKER))return outline;
 outline=once(outline,'            const view = world.resource(Views).get(camEid);\n            if (!view?.framebuffer) continue;\n            const cameraMask',
  '            const view = world.resource(Views).get(camEid);\n            if (!view?.framebuffer || primaryOwnsView(world, view)) continue;\n            const cameraMask','outline camera loop');
 return `${PRIMARY_IMAGE_MARKER}\nimport { primaryOwnsView } from "../../core/rendering/phase-geometry";\n`+outline;
}
