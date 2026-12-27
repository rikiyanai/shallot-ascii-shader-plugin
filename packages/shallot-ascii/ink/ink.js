/** The shaders that turn the pictures of a view into marks of the font, and draw
 * them. The stages share one module, so each reads what the one before wrote. */
import { common } from '../surface/view-shader.js';
import { marks } from './marks.js';
import { rows } from './rows.js';
import { settle } from './settle.js';
import { strokes } from './strokes.js';
export { fontHash, glyphs, indices, masks } from './font.js';
export { spaceGaps } from './native-tone-layout.js';
export const buildInk = common + strokes + marks + rows + settle;
export const display = common + `
@group(0) @binding(4) var<storage,read> marks:array<Mark>;
struct Quad {@builtin(position) pos:vec4f,@location(0) @interpolate(flat) mark:vec4u}
@vertex fn letter(@builtin(vertex_index) v:u32,@builtin(instance_index) i:u32)->Quad{
 let a=marks[i];let uv=vec2u(v&1u,v>>1u);
 let p=vec2f(f32(a.x)-8.0,f32(a.row*17u))+vec2f(uv)*vec2f(32,17);
 return Quad(vec4f(p/vec2f(view.extent.xy)*vec2f(2,-2)+vec2f(-1,1),0,1),vec4u(a.x,a.row,a.glyph,a.color));
}
@fragment fn ink(q:Quad)->@location(0) vec4f{
 let p=vec2u(q.pos.xy);let x=p.x+8u-q.mark.x;let y=p.y-q.mark.y*17u;
 if(x>=32u||y>=17u||(font[q.mark.z*20u+1u+y]&(1u<<x))==0u){discard;}
 let color=q.mark.w;
 return vec4f(vec3f(vec3u((color>>16u)&255u,(color>>8u)&255u,color&255u))/255.0,1);
}
@vertex fn sheet(@builtin(vertex_index) v:u32)->@builtin(position) vec4f{
 return vec4f(vec2f(f32(v&1u),f32(v>>1u))*4-1,0,1);
}
@fragment fn mesh(@builtin(position) pos:vec4f)->@location(0) vec4f{
 let p=vec2i(pos.xy);let s=at(p);let shade=select(0.0,0.23+0.72*max(0.0,dot(view.light.xyz,s.xyz)),s.w!=0);
 return vec4f(vec3f(shade),1);
}
@fragment fn drawing(@builtin(position) pos:vec4f)->@location(0) vec4f{
 return vec4f(vec3f(select(1.0,0.0,any(edge(vec2i(pos.xy))!=vec2i(0)))),1);
}
`;
