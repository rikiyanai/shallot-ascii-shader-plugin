/** The existing D10 field classifier, shared by underdrawing and selection.
 * This preserves its current n·v-valley implementation; it does not claim
 * that image-space valleys establish an exact surface-curvature derivative.
 * Callers bind depthField, normalField and ownerField from the SAME pose. */
export const D10_LINE_CLASSES=/* wgsl */`
struct D10Sample {d:f32,n:vec3f,o:vec2u,ndv:f32,on:bool}
fn d10Unproject(q:vec2f,d:f32,extent:vec2f,worldFromClip:mat4x4f)->vec3f{
 let p=worldFromClip*vec4f(q/extent*vec2f(2,-2)+vec2f(-1,1),d,1);return p.xyz/p.w;
}
fn d10At(q:vec2i,extent:vec2f,worldFromClip:mat4x4f)->D10Sample{
 if(any(q<vec2i(0))||any(q>=vec2i(extent))){return D10Sample(0.0,vec3f(0),vec2u(0),0.0,false);}
 let o=textureLoad(ownerField,q,0).xy;let d=textureLoad(depthField,q,0).x;
 if((o.x|o.y)==0u||d<=0.0){return D10Sample(0.0,vec3f(0),vec2u(0),0.0,false);}
 let e=textureLoad(normalField,q,0).xy;var n=vec3f(e,1.0-abs(e.x)-abs(e.y));
 if(n.z<0.0){n=vec3f((vec2f(1.0)-abs(n.yx))*select(vec2f(-1.0),vec2f(1.0),n.xy>=vec2f(0)),n.z);}
 n=normalize(n);let c=vec2f(q)+vec2f(.5);
 // For an affine inverse projection, near(1)-surface(d) is exactly
 // (1-d)*column2/w. Its direction is constant across the orthographic view.
 // Keep the original calculation for perspective and the d==1 endpoint.
 var v:vec3f;
 if(worldFromClip[0].w==0.0&&worldFromClip[1].w==0.0&&worldFromClip[2].w==0.0&&worldFromClip[3].w!=0.0&&d<1.0){v=normalize(worldFromClip[2].xyz/worldFromClip[3].w);}
 else{v=normalize(d10Unproject(c,1.0,extent,worldFromClip)-d10Unproject(c,d,extent,worldFromClip));}
 let s=dot(n,v);return D10Sample(d,select(n,-n,s<0.0),o,abs(s),true);
}
fn d10Same(a:D10Sample,b:D10Sample)->bool{return b.on&&all(a.o==b.o)&&abs(a.d-b.d)<=.03*max(a.d,b.d);}
// Bits: silhouette/depth step, occluding contour, contact/opening, crease,
// suggestive contour. Ranking and display consume the SAME classifications.
fn d10Classes(q:vec2i,extent:vec2f,worldFromClip:mat4x4f)->u32{return d10ClassesAt(q,extent,worldFromClip,d10At(q,extent,worldFromClip));}
// A caller that already sampled this exact centre can share it unchanged.
fn d10ClassesAt(q:vec2i,extent:vec2f,worldFromClip:mat4x4f,c:D10Sample)->u32{
 if(!c.on){return 0u;}
 var axes=array<vec2i,4>(vec2i(1,0),vec2i(0,1),vec2i(1,1),vec2i(1,-1));var classes=0u;
 for(var k=0u;k<2u;k++){
  // The field's own edge is not a form edge: a neighbour outside the field is not background.
  if(any(q+axes[k]>=vec2i(extent))||any(q-axes[k]<vec2i(0))){continue;}
  let a=d10At(q+axes[k],extent,worldFromClip);let b=d10At(q-axes[k],extent,worldFromClip);
  if(!a.on||!b.on){classes|=1u;continue;}
  // A depth step needs a break: one smooth surface (same form, continuous normal) has none.
  let even=all(a.o==c.o)&&all(b.o==c.o)&&dot(a.n,c.n)>.995&&dot(b.n,c.n)>.995;
  if(2.0*c.d-a.d-b.d>.03*c.d&&!even){classes|=1u;}
  // A contact is two surfaces meeting at an angle; a seam between coplanar meshes (ground tiles) is no line.
  if(!all(a.o==c.o)&&abs(a.d-c.d)<=.03*c.d&&dot(a.n,c.n)<.995){classes|=4u;}
  // A crease is a sharp mesh edge: the two pixels lie in different smooth patches of one source (the
  // includer's d10Patch, compiled once per mesh). Without a part graph (NONE) the normal field decides:
  // two faces facing the eye (n.v >= .12, outside the contour band) whose normals turn 40 degrees.
  let pc=d10Patch(q,c.o);let pa=d10Patch(q+axes[k],a.o);
  if(d10Same(c,a)&&select(dot(c.n,a.n)<.766&&c.ndv>=.12&&a.ndv>=.12,pc!=pa,pc!=0xffffffffu&&pa!=0xffffffffu)){classes|=8u;}
 }
 if(c.ndv<.12){for(var k=0u;k<2u;k++){
  let a=d10At(q+axes[k],extent,worldFromClip);let b=d10At(q-axes[k],extent,worldFromClip);
  if((d10Same(c,a)&&a.ndv>=.12)||(d10Same(c,b)&&b.ndv>=.12)){classes|=2u;}
 }}
 // Suggestive contour (DeCarlo et al.): kr=0 with D_w kr>0, w the view vector projected into the
 // tangent plane. In image space: n.v has a valley along w's screen direction (first difference
 // changes sign: kr=0) with a clearly positive second difference across 3 px (D_w kr>0).
 if((classes&3u)==0u&&c.ndv<.9&&all(q>vec2i(3))&&all(q<vec2i(extent)-vec2i(4))){
  let mid=vec2f(q)+vec2f(.5);let at=d10Unproject(mid,c.d,extent,worldFromClip);
  let v=normalize(d10Unproject(mid,1.0,extent,worldFromClip)-at);let w=v-dot(v,c.n)*c.n;
  let sx=d10Unproject(mid+vec2f(1,0),c.d,extent,worldFromClip)-at;let sy=d10Unproject(mid+vec2f(0,1),c.d,extent,worldFromClip)-at;
  let s=vec2f(dot(w,sx)/max(dot(sx,sx),1e-12),dot(w,sy)/max(dot(sy,sy),1e-12));
  if(length(s)>1e-6){let step=vec2i(round(normalize(s)*1.5));
   let a1=d10At(q+step,extent,worldFromClip);let b1=d10At(q-step,extent,worldFromClip);
   let a3=d10At(q+3*step,extent,worldFromClip);let b3=d10At(q-3*step,extent,worldFromClip);
   if(d10Same(c,a1)&&d10Same(c,b1)&&d10Same(c,a3)&&d10Same(c,b3)&&c.ndv<=a1.ndv&&c.ndv<=b1.ndv
    &&a3.ndv+b3.ndv-2.0*c.ndv>.088){classes|=16u;}}
 }
 return classes;
}
`;
