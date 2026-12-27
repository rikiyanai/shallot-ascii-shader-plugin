// A mesh may supply a constant diffuse colour when it is authoritative
// for every instance. Per-instance tints and textures need per-pixel data.
export const SurfacePaint = { create: () => new Map() };
/** Meshes that are a body of water, by handle. */
export const LiquidMeshes = { create: () => new Set() };
// Bits 12–27 hold the face ID and 28–30 hold the material family.
// Carry the lighting model in bit 31 so temporal support cannot cross it.
export const unlitFlag = 0x80000000;
// Three low flag bits carry the material's diffuse absorption. Missing or
// textured albedo stays neutral, leaving the lighting term unchanged.
export function absorption(paint, diffuse, unlit = false) {
    const color = paint ?? diffuse;
    if (!color)
        return unlit ? unlitFlag : 0;
    const luma = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2];
    // An unlit constant supplies the final linear colour before the
    // camera grade. Encode its darkness directly, without diffuse limits.
    if (unlit)
        return unlitFlag + (Math.round(7 * Math.max(0, Math.min(1, 1 - luma))) << 4);
    // Reserve the upper tonal range for shadows and deliberately painted ink.
    // Level four is a single dot in direct light. Higher values would merge
    // both lit and shadowed sides of an ordinary diffuse surface into colons.
    const level = Math.round(7 * Math.max(0, 1 - Math.max(0, luma) / 0.45));
    return (paint ? level : Math.min(level, 4)) << 4;
}
export const localLighting = `
// The first record carries the camera grade. Remaining records describe
// scene lights in world space, with radius falloff and optional spot cones.
@group(0) @binding(15) var<storage,read> lighting:array<vec4f>;
fn directLamp(i:u32,p:vec3f)->f32{
 let delta=p-lighting[i].xyz;
 let r2=max(.01,dot(delta,delta));
 let falloff=max(0.,1.-r2/lighting[i].w);
 let axis=lighting[i+1u];
 let cone=select(1.,smoothstep(axis.w,lighting[i+2u].y,dot(delta*inverseSqrt(r2),axis.xyz)),axis.w>=-1.);
 return falloff*falloff*cone*lighting[i+2u].x/(1.+r2);
}
// Developed paint already holds the camera's exposure in its covered share.
fn localTone(shade:f32,world:vec3f,n:vec3f,unlit:bool,developed:f32)->f32{
 let grade=lighting[0];
 var diffuse=0.;var scatter=0.;
 let ray=world-view.eye.xyz;
 for(var i=1u;i<1u+u32(grade.x)*3u;i+=3u){
  let source=lighting[i].xyz;
  if(!unlit){diffuse+=max(0.,dot(n,normalize(source-world)))*directLamp(i,world);}
  if(view.fog.x>0.&&lighting[i+2u].z>0.){
   // Integrate only the part of the view ray inside this light's range.
   let span=max(.001,length(ray));let dir=ray/span;
   let toLight=source-view.eye.xyz;
   let projection=dot(toLight,dir);
   let radius=sqrt(max(0.,lighting[i].w-dot(toLight,toLight)+projection*projection));
   let lo=max(0.,projection-radius);let hi=min(span,projection+radius);
   if(hi>lo){
    let step=(hi-lo)/8.;
    for(var j=0;j<8;j++){
     scatter+=step*directLamp(i,view.eye.xyz+dir*(lo+step*(f32(j)+.5)));
    }
   }
  }
 }
 let medium=view.fog.x*scatter;
 // The illuminated fog is visible against its denser surroundings.
 // Do not blanket the sky, floor and every unlit face with one pattern.
 let air=1.-exp(-view.fog.x*length(ray));
 let absorption=max(shade,min(.48,air*2.2)*(1.-abs(n.y)));
 let luminance=1.-absorption/(1.+diffuse+medium);
 return clamp(1.-luminance*exp2(grade.y*(1.-developed)),0.,1.);
}
`;
// Native material programs draw into their own small target.
// Two samples a cell on each axis. A cell is 16 by 17 pixels.
export const sampleSize = [8, 8.5];
// History marks a cell whose material program supplied all of its light: a
// family of its own, and a level that lets a flat face change its density.
export const programPaint = 0x70000a00;
/** Read by the section pass at each text cell's centre. */
export const nativePaint = `
@group(0) @binding(17) var nativePaint:texture_2d<f32>;
// over: display encoded colour as shown on black, and coverage.
// side: zero, or the place of a mark group that stands for one half only.
struct Paint {over:vec4f,side:u32}
fn darkness(color:vec3f)->f32{return 1.0-clamp(dot(color,vec3f(0.2126,0.7152,0.0722)),0.0,1.0);}
// A painted value as ink on paper, judged against the same surface around it.
// Paper is the light part of a strong pattern, so a light square needs no marks
// beside a dark one. And where the surface itself is as light as paper, a trace
// shows by how much darker it is, however light it still is.
fn patternInk(texel:vec2i,owner:vec2u,value:f32)->f32{
 var low=value;var high=value;
 let size=vec2i(textureDimensions(nativePaint));
 for(var k=0u;k<32u;k++){
  let turn=array<vec2i,8>(vec2i(1,0),vec2i(1,1),vec2i(0,1),vec2i(-1,1),vec2i(-1,0),vec2i(-1,-1),vec2i(0,-1),vec2i(1,-1))[k&7u];
  let q=texel+turn*array<i32,4>(2,4,7,11)[k>>3u];
  if(any(q<vec2i(0))||any(q>=size)){continue;}
  let pixel=vec2i((vec2f(q)+0.5)*vec2f(${sampleSize}));
  if(any(pixel>=vec2i(view.extent.xy))||any(textureLoad(owners,pixel,0).xy!=owner)){continue;}
  let c=textureLoad(nativePaint,q,0);if(c.w<=0.99){continue;}
  let d=darkness(c.rgb);low=min(low,d);high=max(high,d);
 }
 let span=high-low;
 let trace=1.5*max(0.0,value-low-0.02)*(1.0-smoothstep(0.25,0.35,low));
 let pattern=smoothstep(0.3,0.7,(value-low)/max(span,0.01));
 return mix(min(1.0,value+trace),value*pattern,smoothstep(0.2,0.35,span));
}
fn paintOver(p:vec2i,owner:vec2u)->Paint{
 var out=Paint(vec4f(0),0u);
 if(textureDimensions(nativePaint).x<2u){return out;}
 // Two halves of the cell. Tone glyphs hold their ink near the baseline, so
 // the lower sample says more about the place where a mark will stand.
 var parts=array<vec4f,2>(vec4f(0),vec4f(0));var weight=vec2f(0);
 for(var k=0;k<4;k++){
  let texel=p/vec2i(16,17)*2+vec2i(k&1,k>>1u);
  let pixel=vec2i((vec2f(texel)+0.5)*vec2f(${sampleSize}));
  if(any(pixel>=vec2i(view.extent.xy))||any(textureLoad(owners,pixel,0).xy!=owner)){continue;}
  let w=select(1.0,3.0,k>1);
  parts[k&1]+=w*textureLoad(nativePaint,texel,0);weight[k&1]+=w;
 }
 out.over=(parts[0]+parts[1])/max(weight.x+weight.y,1.0);
 if(out.over.w<=0.99||min(weight.x,weight.y)==0.0){return out;}
 // A pattern finer than a cell averages to one grey, and its marks to one
 // even row. Where one half reads as paper, the marks belong to the other.
 let left=parts[0]/weight.x;let right=parts[1]/weight.y;
 let dark=vec2f(darkness(left.rgb),darkness(right.rgb));
 if(abs(dark.x-dark.y)>0.2&&min(dark.x,dark.y)<0.5){
  out.over=select(right,left,dark.x>dark.y);out.side=select(4u,12u,dark.x>dark.y);
 }
 let ink=patternInk(p/vec2i(16,17)*2,owner,darkness(out.over.rgb));
 out.over=vec4f(vec3f(1.0-ink),out.over.w);
 return out;
}
// Ink stands for displayed darkness. Light adds before the display curve,
// so glass lets exactly its uncovered share of the drawing behind it through.
fn paintedShade(shade:f32,paint:vec4f)->f32{
 let own=pow(1.0-darkness(paint.rgb),2.2);
 return 1.0-pow(clamp(own+pow(1.0-shade,2.2)*(1.0-paint.w),0.0,1.0),1.0/2.2);
}
`;
// Material marks share the legal native gap solver with shaded tone.
export const surfaceMarks = (waterGlyph, turfGlyph) => `
// Lit water and turf carry no shade, so they would stay blank paper. Give
// them sparse groups fixed to the world. Every grid level is a subset of the
// next finer one: a cell inherits the point of one of its two halves on each
// axis, down to a fixed base. A zoom or a depth change can then add or drop
// single groups, but never exchanges the whole field. Bits 12-15 move the
// group from the middle of the cell to its point's column. Bit 11 is the turf
// mark, whose glyph number does not fit the low byte.
fn mixBits(a:u32,b:u32,c:u32)->u32{
 var k=(a*0x9e3779b1u)^(b*0x85ebca77u)^(c*0xc2b2ae3du);k^=k>>15u;k*=0x2c1b3c6du;k^=k>>12u;k*=0x297a2d39u;k^=k>>15u;return k;
}
// One choice for a whole row of a level keeps its points evenly apart. A choice
// for each cell put neighbours side by side, and the row can draw only one.
fn half(level:i32,row:i32)->i32{return i32(mixBits(u32(level+64),0u,u32(row))&1u);}
const markBase=-6;
// The base cell whose centre is the point of this cell.
fn markPoint(level:i32,cell:i32,row:i32)->i32{
 var c=cell;
 for(var l=level;l>markBase;l--){c=c*2+half(l,row);}
 return c;
}
// A point outside the next coarser level leaves at its own moment on the way,
// and before the level itself changes.
fn markStays(level:i32,cell:i32,row:i32,scale:f32,chance:u32)->bool{
 return (cell&1)==half(level+1,row)||scale-f32(level)+0.5<0.88*f32(chance&255u)/256.0;
}
// Log size of one cell across and in depth where a pixel step is this wide.
// The cell is wide enough that one row holds at most one point in depth. The
// level plane stands in for the surface: a wave must not change the level.
fn markScale(wide:f32,ray:vec3f)->vec2f{
 let across=log2(wide*3.0);
 return vec2f(across,max(across,log2(wide*length(ray)/max(abs(ray.y),1e-6)*1.5)));
}
// Broad calm channels. Two octaves blend, so their outline has no level step.
fn calm(world:vec2f,scale:f32)->f32{
 let l=floor(scale);let a=vec2i(floor(world*exp2(-l-2)));let b=vec2i(floor(world*exp2(-l-3)));
 return mix(f32(mixBits(u32(a.x),u32(a.y),u32(i32(l)+64))&255u),f32(mixBits(u32(b.x),u32(b.y),u32(i32(l)+65))&255u),scale-l)/256.0;
}
// The scale at which a point leaves the page while the view widens.
fn markLeaves(level:i32,cell:i32,row:i32,chance:u32)->f32{
 var c=cell;var l=level;
 for(;l<level+8&&(c&1)==half(l+1,row);l++){c=c>>1u;}
 return f32(l)-0.5+0.88*f32(chance&255u)/256.0;
}
fn surfaceMark(cell:vec2u)->u32{
 let slot=cell.y*view.extent.z+cell.x;let held=history[currentCell(slot)];
 let water=(held.w&1u)!=0u;let turf=((held.w>>28u)&7u)==3u;
 if(!(water||turf)||held.z==0u||cell.x==0u){return 0u;}
 let p=vec2i(cell*vec2u(16,17))+vec2i(8);
 let n=at(p).xyz;
 if(abs(n.y)<select(0.6,0.8,water)){return 0u;}
 let q=(vec2f(p)+0.5)/vec2f(view.extent.xy)*vec2f(2,-2)+vec2f(-1,1);
 let z=bitcast<f32>(held.z);
 let h=view.inverseClip*vec4f(q,z,1);let world=h.xyz/h.w;
 let a=view.inverseClip*vec4f(q+vec2f(32.0/f32(view.extent.x),0),z,1);
 let wide=max(distance(a.xyz/a.w,world),1e-6);
 let ray=world-view.eye.xyz;let centre=view.clip*vec4f(world,1);
 let turned=abs(ray.x)>abs(ray.z);
 let near=markScale(wide,ray);let scale=select(near,near.yx,turned);
 let level=max(vec2i(round(scale)),vec2i(markBase));
 let size=exp2(vec2f(level));
 let g=floor(world.xz/size);
 let side=vec2i(select(vec2f(-1),vec2f(1),world.xz/size-g>=vec2f(0.5)));
 for(var j=0;j<4;j++){
  let node=vec2i(g)+side*vec2i(j&1,j>>1u);
  let row=markPoint(level.y,node.y,0);
  let column=markPoint(level.x,node.x,row);
  let xz=(vec2f(vec2i(column,row))+0.5)*exp2(f32(markBase));
  let y=world.y-dot(n.xz,xz-world.xz)/n.y;
  let clip=view.clip*vec4f(xz.x,y,xz.y,1);
  if(clip.w<=0){continue;}
  let at2=pixelOf(clip);
  if(any(at2<vec2f(0))||any(vec2u(at2)/vec2u(16,17)!=cell)){continue;}
  // Judge the level at the point, not at the text cell that shows it now.
  let own=markScale(wide*clip.w/centre.w,vec3f(xz.x,y,xz.y)-view.eye.xyz);
  let fine=select(own,own.yx,turned);
  let k=mixBits(u32(column),u32(row),3u);
  if(!markStays(level.y,node.y,0,fine.y,k>>16u)||!markStays(level.x,node.x,row,fine.x,k>>8u)){continue;}
  // A point keeps one channel size for as long as it is drawn.
  let leaves=min(markLeaves(level.x,node.x,row,k>>8u)-select(0.0,own.y-own.x,turned),
                 markLeaves(level.y,node.y,0,k>>16u)-select(own.y-own.x,0.0,turned));
  if(calm(xz,leaves)<select(0.2,0.36,water)){continue;}
  let count=2u+(k>>4u)%select(2u,3u,water);
  // The world point is the current anchor. A prior group in this cell may
  // belong to a different point after motion, a depth change or an LOD step.
  // Without correspondence it supplies no remembered count or offset.
  return (((u32(at2.x)&15u)^8u)<<12u)|(count<<8u)|select(1u<<11u,${waterGlyph},water);
 }
 return 0u;
}
fn groupCentre(tone:u32)->u32{return ((tone>>12u)&15u)^8u;}
fn groupGlyph(tone:u32)->u32{return select(tone&255u,${turfGlyph},(tone&2048u)!=0u);}
`;
// Receiver tone and pigment share the declared material and current support.
export const materialTone = (id) => `
// History is immutable during this pass. Decide density from a connected
// receiver neighborhood before contour layout subdivides the row.
fn toneCount(strength:u32,support:u32)->u32{
 if(strength>=153u&&support>=2u){return 4u;}
 if(strength>=128u&&support>=1u){return 3u;}
 return select(1u,2u,strength>=101u);
}
// Character transitions are closer together than density transitions.
// Only the two pigments sharing this boundary can move it.
fn toneBoundary(limit:u32,low:u32,high:u32,previous:u32)->u32{
 return limit+select(0u,5u,previous==low)-select(0u,5u,previous==high);
}
fn pigment(material:u32,value:u32,turn:bool,previous:u32)->u32{
 if((material&1u)!=0u){return ${id('~')};}
 let dot=${id('.')};let colon=${id(':')};let semi=${id(';')};
 switch (material>>28u)&7u{
  case 1u:{return select(${id("'")},${id('-')},value>=toneBoundary(196u,${id("'")},${id('-')},previous));}
  case 2u:{return select(${id(',')},semi,value>=toneBoundary(181u,${id(',')},semi,previous));}
  case 3u:{return ${id("'")};}
  case 4u:{return select(dot,colon,value>=toneBoundary(176u,dot,colon,previous));}
  default:{
   let low=toneBoundary(105u,dot,colon,previous);
   let high=toneBoundary(select(165u,120u,turn),colon,semi,previous);
   return select(select(dot,colon,value>=low),semi,value>=high);
  }
 }
}
fn toneRequest(light:u32,support:u32,mean:u32,darkest:u32,planar:bool,material:u32)->u32{
 let value=light&255u;
 let kept=(light>>20u)&15u;
 // Bound either side of a density transition by the support available
 // now. Lost neighbors immediately reduce the maximum permissible count.
 let margin=select(0u,8u,kept>0u);
 if(value+margin<select(76u,164u,support==0u)){return 0u;}
 let group=select(light&0xffff0000u,0u,(light&shadingOnly)!=0u);
 var strength=min(150u,mean);var count=1u;
 // A flat face keeps one even mark a cell, unless its declared paint is
 // dark. Levels 1–4 include diffuse materials. Liquids have their own mark.
 if(!planar||view.fog.x!=0||(((material>>9u)&7u)>4u&&(material&1u)==0u)){
  strength=select((2u*mean+darkest)/3u,mean,planar);
  count=toneCount(strength,support);
  if(kept!=0u&&kept!=count&&toneCount(select(strength-8u,strength+8u,kept>count),support)==kept){count=kept;}
 }
 // Half a cell holds two marks. Their place follows the pattern itself, so a
 // group remembered at another place has no say in it.
 let side=(light>>8u)&15u;
 if(side!=0u){return (side<<12u)|pigment(material,strength,!planar,light>>24u)|(min(count,2u)<<8u);}
 // Resolve the whole request in parallel. The serial gap solver receives
 // the native glyph and count, with the validated group in the upper half.
 return group|pigment(material,strength,!planar,light>>24u)|(count<<8u);
}
fn regionTone(cell:vec2u,light:u32)->u32{
 let value=light&255u;
 if(value<76u&&(light>>16u)==0u){return 0u;}
 let slot=cell.y*view.extent.z+cell.x;
 let anchor=history[currentCell(slot)];
 let p=vec2i(cell*vec2u(16,17))+vec2i(8);
 let n=at(p);
 var support=0u;var sum=0u;var planar=true;
 var darkest=value;
 for(var j=0;j<4;j++){
  let step=select(vec2i(1,0),vec2i(0,1),j>=2)*select(1,-1,j%2==1);
  let q=vec2i(cell)+step;
  if(any(q<vec2i(0))||any(q>=vec2i(view.extent.zw))){continue;}
  let other=history[currentCell(u32(q.y)*view.extent.z+u32(q.x))];
  if(any(anchor.xy!=other.xy)||((anchor.w^other.w)&0xfffffe01u)!=0u){continue;}
  let sample=at(p+step*vec2i(16,17));
  if(!continuity(n,sample)){continue;}
  planar=planar&&dot(n.xyz,sample.xyz)>0.985;
  let neighbor=(other.w>>1u)&255u;
  if(neighbor>=76u){support++;sum+=neighbor;darkest=max(darkest,neighbor);}
 }
 // A program's pattern is detail, not a gradient to even out. Its darkness is
 // the displayed one, so a round face needs no darker marks than a flat one.
 if(((anchor.w>>28u)&7u)==7u){return toneRequest(light,support,value,value,true,anchor.w);}
 let mean=(3u*value+sum)/(3u+support);
 return toneRequest(light,support,mean,darkest,planar,anchor.w);
}
`;
