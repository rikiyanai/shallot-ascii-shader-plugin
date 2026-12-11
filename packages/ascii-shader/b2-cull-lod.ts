import {ROLE_ENTRIES} from './grammar/role-bank.ts';

/** G4 B2 level of detail (G3.3.2): each form's band per role class, from the projected rows of
 * the form, with the band edges of that class read from the A5 role bank's size bands (never one
 * global edge set), and the level HELD per form and class across frames: a form keeps its band
 * while its rows stay inside that band's own range in the bank; the gaps between the bank's
 * ranges are the hold zones (hysteresis comes from the data, not a constant).
 * Edges: [class][band s,m,l] -> [min rows, max rows]; a band a class lacks takes the union over
 * all classes. Held: one u32 per form x class (band + 1; 0 = none yet), then the form keys: two
 * u32 per form, the exact owner (entity or row, source draw) + 1, claimed once and never moved,
 * so a form keeps its slot and its held band across frames (no folded hash shares a band). */
export const B2_CLASSES=['rim_cap','shoulder','flank','return_base'] as const;
export const B2_FORMS=65521,B2_HELD_BYTES=B2_FORMS*24;
const BANDS=['s','m','l'];
export function bandEdges():Float32Array{
 const range=(pick:(e:{role:string;size_band:{rows:number;band:string}})=>boolean,band:string)=>{
  const rows=(ROLE_ENTRIES as {role:string;size_band:{rows:number;band:string}}[]).filter(e=>pick(e)&&e.size_band.band===band).map(e=>e.size_band.rows);
  return rows.length?[Math.min(...rows),Math.max(...rows)]:undefined;
 };
 const out=new Float32Array(B2_CLASSES.length*BANDS.length*2);
 B2_CLASSES.forEach((role,c)=>BANDS.forEach((band,b)=>out.set(range(e=>e.role===role,band)??range(()=>true,band)!,(c*3+b)*2)));
 return out;
}
/** WGSL: `b2Band(form, role, rows)`; binds `b2Edges` (uniform, 24 f32) and `b2Held` (storage atomics). */
export function b2Wgsl(group:number,edgesBinding:number,heldBinding:number):string{return /* wgsl */`
@group(${group}) @binding(${edgesBinding}) var<uniform> b2Edges:array<vec4f,6>;
@group(${group}) @binding(${heldBinding}) var<storage,read_write> b2Held:array<atomic<u32>>;
// The form slot of an owner (1..B2_FORMS-1): the probe claims each key word only while it is empty,
// so the slot whose two words both hold this owner is its own; 0 when the table is full.
fn b2Claim(at:u32,v:u32)->bool{loop{let r=atomicCompareExchangeWeak(&b2Held[at],0u,v);if(r.exchanged||r.old_value==v){return true;}if(r.old_value!=0u){return false;}}}
fn b2Form(o:vec2u)->u32{
 let k=o+vec2u(1u);var slot=(o.x*0x9e3779b1u+o.y*0x85ebca77u)%${B2_FORMS-1}u;
 for(var i=0u;i<64u;i++){
  let at=${B2_FORMS*4}u+(slot+1u)*2u;
  if(atomicLoad(&b2Held[at])==k.x&&atomicLoad(&b2Held[at+1u])==k.y){return slot+1u;}
  if(b2Claim(at,k.x)&&b2Claim(at+1u,k.y)){return slot+1u;}
  slot=(slot+1u)%${B2_FORMS-1}u;
 }
 return 0u;
}
fn b2Edge(role:u32,band:u32,top:u32)->f32{let i=(role*3u+band)*2u+top;return b2Edges[i/4u][i%4u];}
fn b2Band(form:u32,role:u32,rows:f32)->u32{
 let key=form*4u+role;let held=atomicLoad(&b2Held[key]);
 // Held band h rises only at band h+1's minimum and falls only at or below band h-1's maximum.
 if(held>0u){let h=held-1u;if((h==0u||rows>b2Edge(role,h-1u,1u))&&(h==2u||rows<b2Edge(role,h+1u,0u))){return h;}}
 var band=0u;if(rows>=b2Edge(role,1u,0u)){band=1u;}if(rows>=b2Edge(role,2u,0u)){band=2u;}
 atomicStore(&b2Held[key],band+1u);return band;
}`;}
