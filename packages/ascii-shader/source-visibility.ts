/** Exact native-path visibility, independent of glyph construction. Serial
 * and cooperative path consumers use these same clipping and sample rules. */
export const SOURCE_VISIBILITY=/* wgsl */`
struct FeatureClip {a:vec4f,b:vec4f,interval:vec2f}
fn featureClip(a:vec4f,b:vec4f)->FeatureClip{
 if(!all(abs(a)<=vec4f(3.4028234e38))||!all(abs(b)<=vec4f(3.4028234e38))){return FeatureClip(vec4f(0),vec4f(0),vec2f(0));}
 var lo=0.0;var hi=1.0;
 let fa=array<f32,7>(a.w-1e-6,a.w+a.x,a.w-a.x,a.w+a.y,a.w-a.y,a.z,a.w-a.z);
 let fb=array<f32,7>(b.w-1e-6,b.w+b.x,b.w-b.x,b.w+b.y,b.w-b.y,b.z,b.w-b.z);
 for(var k=0u;k<7u;k++){if(fa[k]<0.0&&fb[k]<0.0){return FeatureClip(vec4f(0),vec4f(0),vec2f(0));}let delta=fb[k]-fa[k];if(fa[k]<0.0){lo=max(lo,-fa[k]/delta);}else if(fb[k]<0.0){hi=min(hi,-fa[k]/delta);}}
 if(lo>hi){return FeatureClip(vec4f(0),vec4f(0),vec2f(0));}return FeatureClip(mix(a,b,lo),mix(a,b,hi),vec2f(lo,hi));
}

struct FeatureBounds {a:vec4f,b:vec4f,interval:vec2f,range:vec2f,start:vec2f,finish:vec2f,samples:u32,valid:u32}
struct FeatureSample {point:vec2f,parameter:f32,owner:vec2u,valid:u32}
fn featureBounds(originalA:vec4f,originalB:vec4f)->FeatureBounds{
 var result:FeatureBounds;
 let clips=featureClip(originalA,originalB);let ca=clips.a;let cb=clips.b;if(ca.w<=0.0||cb.w<=0.0){return result;}
 let pa=p.rect.xy+(ca.xy/ca.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;let pb=p.rect.xy+(cb.xy/cb.w*vec2f(.5,-.5)+vec2f(.5))*p.rect.zw;
 if(!all(abs(pa)<=vec2f(3.4028234e38))||!all(abs(pb)<=vec2f(3.4028234e38))){return result;}
 var lo=0.0;var hi=1.0;let delta=pb-pa;
 for(var axis=0u;axis<2u;axis++){
  if(abs(delta[axis])<1e-9){if(pa[axis]<0.0||pa[axis]>f32(p.page[axis])-1e-3){return result;}}
  else{let a=-pa[axis]/delta[axis];let b=(f32(p.page[axis])-1e-3-pa[axis])/delta[axis];lo=max(lo,min(a,b));hi=min(hi,max(a,b));}
 }
 if(lo>hi){return result;}
 let start=clamp(mix(pa,pb,lo),vec2f(0),vec2f(p.page.xy)-vec2f(1e-3));let finish=clamp(mix(pa,pb,hi),vec2f(0),vec2f(p.page.xy)-vec2f(1e-3));
 return FeatureBounds(ca,cb,clips.interval,vec2f(lo,hi),start,finish,u32(ceil(length(finish-start)/2.0)),1u);
}
fn featureSample(bounds:FeatureBounds,k:u32,owner:vec2u,exact:bool,sourceSegment:u32)->FeatureSample{
 let t=mix(bounds.range.x,bounds.range.y,f32(k)/f32(max(1u,bounds.samples)));let point=mix(bounds.start,bounds.finish,f32(k)/f32(max(1u,bounds.samples)));let xy=vec2i(floor(point));
 var result:FeatureSample;result.point=point;
 if(any(xy<vec2i(0))||any(xy>=vec2i(p.page.xy))){return result;}let q=at(xy.x,xy.y);
 let perspective=t*bounds.a.w/((1.0-t)*bounds.b.w+t*bounds.a.w);let clip=mix(bounds.a,bounds.b,perspective);let homogeneous=p.worldFromClip*clip;let world=homogeneous.xyz/homogeneous.w;
 var supported=false;var supportOwner=vec2u(0u);var nearest=3.4028234e38;var hidden=false;
 for(var probe=0u;probe<5u;probe++){
  let offset=array<vec2i,5>(vec2i(0),vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1))[probe];
  let sample=clamp(q+offset,vec2i(0),vec2i(p.field.xy)-vec2i(1));let depth=textureLoad(depthField,sample,0).x;if(depth<=0.0){continue;}
  let seen=textureLoad(ownerField,sample,0).xy;if(exact&&probe>0u&&any(seen!=owner)){continue;}
  let surface=d10Unproject(vec2f(sample)+vec2f(.5),depth,extent(),p.worldFromClip);
  let width=distance(surface,d10Unproject(vec2f(sample)+vec2f(1.5,.5),depth,extent(),p.worldFromClip));let error=distance(world,surface);
  if(probe==0u&&(!exact||any(seen!=owner))){let eye=d10Unproject(vec2f(sample)+vec2f(.5),1.0,extent(),p.worldFromClip);hidden=distance(world,eye)>distance(surface,eye)+2.0*width;}
  if((!exact||all(seen==owner))&&error<=6.0*width&&error<nearest){nearest=error;supportOwner=seen;supported=true;}
  if(exact&&supported){break;}
 }
 if(!supported||hidden){return result;}
 result.parameter=f32(sourceSegment)+mix(bounds.interval.x,bounds.interval.y,perspective);result.owner=supportOwner;result.valid=1u;return result;
}
`;
