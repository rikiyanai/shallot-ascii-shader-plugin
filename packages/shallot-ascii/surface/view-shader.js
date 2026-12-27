/** WGSL that every pass over the drawn surfaces starts with: the view, its
 * pictures, and where one surface ends in them. */
export const common = `
struct View {clip:mat4x4f,light:vec4f,extent:vec4u,eye:vec4f,inverseClip:mat4x4f,previousClip:mat4x4f,history:vec4f,fog:vec4f}
@group(0) @binding(0) var<uniform> view:View;
@group(0) @binding(1) var surface:texture_2d<f32>;
@group(0) @binding(2) var owners:texture_2d<u32>;
@group(0) @binding(16) var traits:texture_2d<u32>;
// Source flags, camera clearance and material of the surface at a pixel.
fn traitAt(p:vec2i)->u32{return textureLoad(traits,p,0).x;}
// Owner, instance and traits together, for a test that compares all three.
fn faceOf(p:vec2i)->vec3u{return vec3u(textureLoad(owners,p,0).xy,traitAt(p));}
struct Mark {x:u32,row:u32,glyph:u32,color:u32}
@group(0) @binding(3) var<storage,read> font:array<u32>;
fn at(p:vec2i)->vec4f{return textureLoad(surface,clamp(p,vec2i(0),vec2i(textureDimensions(surface))-1),0);}
@group(0) @binding(10) var depthField:texture_depth_2d;
// Stacked cameras share one depth picture, each in its own equal interval.
// Returns the depth of the camera itself: 0 to 1 for the base camera, over 1
// for a camera in front of it.
fn depthAt(p:vec2i)->f32{return textureLoad(depthField,p,0)*max(view.history.w,1.0);}
// Only contour extraction needs full precision Z. Keep the G-buffer's W
// coverage sentinel for sky, and the perspective path's reciprocal depth.
fn contourAt(p:vec2i)->vec4f{
 let a=at(p);
 if(view.light.w<=0.0||a.w==0.0){return a;}
 let q=clamp(p,vec2i(0),vec2i(textureDimensions(surface))-1);
 return vec4f(a.xyz,1.0+depthAt(q));
}
fn stepLimit(w:f32)->f32{
 return select(0.025*w,2.0*view.light.w,view.light.w>0.0);
}
fn depthTolerance(z:f32,relative:f32)->f32{
 return select(relative*abs(z),2.0*view.light.w,view.light.w>0.0);
}
fn boundary(a:vec4f,b:vec4f)->bool{
 return a.w!=0.0&&(b.w==0.0||abs(a.w-b.w)>stepLimit(max(a.w,b.w))||dot(a.xyz,b.xyz)<0.68);
}
fn edge(p:vec2i)->vec2i{
 let a=contourAt(p);if(a.w==0.0){return vec2i(0);}
 let x=vec2i(1,0);let y=vec2i(0,1);
 // At a crop, use three real samples from inside the picture. Repeating
 // the last sample gives a smooth receding plane a false second derivative.
 let q=clamp(p,vec2i(1),vec2i(view.extent.xy)-2);
 return vec2i(edgeSide(contourAt(vec2i(q.x,p.y)),contourAt(vec2i(q.x,p.y)-x),contourAt(vec2i(q.x,p.y)+x)),
  edgeSide(contourAt(vec2i(p.x,q.y)),contourAt(vec2i(p.x,q.y)-y),contourAt(vec2i(p.x,q.y)+y)));
}
// Inverse depth is linear on a plane. Depth differences alone put the
// diagnostic horizon below the geometry on steeply receding flat ground.
fn edgeSide(a:vec4f,l:vec4f,r:vec4f)->i32{
 if((l.w==0.0)!=(r.w==0.0)){return select(-1,1,r.w==0.0);}
 if(l.w!=0.0&&min(dot(a.xyz,l.xyz),dot(a.xyz,r.xyz))>=0.68){
  if(view.light.w>0.0){
   if(abs(2.0*a.w-l.w-r.w)<stepLimit(a.w)){return 0;}
  }else if(abs(a.w/l.w+a.w/r.w-2.0)<0.025){return 0;}
 }
 let left=boundary(a,l);let right=boundary(a,r);
 // A thin silhouette or the end of a steep ramp can have two breaks.
 // Opposite votes used to erase both. The coplanar test above already
 // removed smooth ramps. Keep the stronger discontinuity on the near side.
 if(view.light.w>0.0&&left&&right&&a.w>=min(l.w,r.w)){
  return select(-1,1,r.w<l.w);
 }
 return i32(right)-i32(left);
}
`;
