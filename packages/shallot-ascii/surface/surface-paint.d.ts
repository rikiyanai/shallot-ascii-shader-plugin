export declare const SurfacePaint: {
    create: () => Map<number, readonly number[]>;
};
/** Meshes that are a body of water, by handle. */
export declare const LiquidMeshes: {
    create: () => Set<number>;
};
export declare const unlitFlag = 2147483648;
export declare function absorption(paint: readonly number[] | undefined, diffuse?: readonly number[], unlit?: boolean): number;
export declare const localLighting = "\n// The first record carries the camera grade. Remaining records describe\n// scene lights in world space, with radius falloff and optional spot cones.\n@group(0) @binding(15) var<storage,read> lighting:array<vec4f>;\nfn directLamp(i:u32,p:vec3f)->f32{\n let delta=p-lighting[i].xyz;\n let r2=max(.01,dot(delta,delta));\n let falloff=max(0.,1.-r2/lighting[i].w);\n let axis=lighting[i+1u];\n let cone=select(1.,smoothstep(axis.w,lighting[i+2u].y,dot(delta*inverseSqrt(r2),axis.xyz)),axis.w>=-1.);\n return falloff*falloff*cone*lighting[i+2u].x/(1.+r2);\n}\n// Developed paint already holds the camera's exposure in its covered share.\nfn localTone(shade:f32,world:vec3f,n:vec3f,unlit:bool,developed:f32)->f32{\n let grade=lighting[0];\n var diffuse=0.;var scatter=0.;\n let ray=world-view.eye.xyz;\n for(var i=1u;i<1u+u32(grade.x)*3u;i+=3u){\n  let source=lighting[i].xyz;\n  if(!unlit){diffuse+=max(0.,dot(n,normalize(source-world)))*directLamp(i,world);}\n  if(view.fog.x>0.&&lighting[i+2u].z>0.){\n   // Integrate only the part of the view ray inside this light's range.\n   let span=max(.001,length(ray));let dir=ray/span;\n   let toLight=source-view.eye.xyz;\n   let projection=dot(toLight,dir);\n   let radius=sqrt(max(0.,lighting[i].w-dot(toLight,toLight)+projection*projection));\n   let lo=max(0.,projection-radius);let hi=min(span,projection+radius);\n   if(hi>lo){\n    let step=(hi-lo)/8.;\n    for(var j=0;j<8;j++){\n     scatter+=step*directLamp(i,view.eye.xyz+dir*(lo+step*(f32(j)+.5)));\n    }\n   }\n  }\n }\n let medium=view.fog.x*scatter;\n // The illuminated fog is visible against its denser surroundings.\n // Do not blanket the sky, floor and every unlit face with one pattern.\n let air=1.-exp(-view.fog.x*length(ray));\n let absorption=max(shade,min(.48,air*2.2)*(1.-abs(n.y)));\n let luminance=1.-absorption/(1.+diffuse+medium);\n return clamp(1.-luminance*exp2(grade.y*(1.-developed)),0.,1.);\n}\n";
export declare const sampleSize: readonly [8, 8.5];
export declare const programPaint = 1879050752;
/** Read by the section pass at each text cell's centre. */
export declare const nativePaint: string;
export declare const surfaceMarks: (waterGlyph: string, turfGlyph: string) => string;
export declare const materialTone: (id: (text: string) => string) => string;
