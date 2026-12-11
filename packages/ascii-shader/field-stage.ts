import {WgslReflect,type TypeInfo,type StructInfo,type FunctionInfo} from 'wgsl_reflect';

interface Attribute {name:string;value:unknown}
type Attributes=readonly Attribute[]|null;
const attributes=(list:Attributes)=>list?.map(a=>`@${a.name}${a.value===null?'':`(${Array.isArray(a.value)?a.value.join(','):a.value})`}`).join(' ')??'';
const value=(list:Attributes,name:string)=>list?.find(a=>a.name===name)?.value;
const typeName=(type:TypeInfo)=>type.getTypeName();
const members=(type:TypeInfo)=>type.isStruct?(type as StructInfo).members:undefined;

function ordinaryFunction(code:string,entry:FunctionInfo):string{
 const start=new RegExp(`@${entry.stage}\\s+fn\\s+${entry.name}\\s*\\(`).exec(code);
 if(!start)throw Error(`Native field cannot find ${entry.stage} entry ${entry.name}`);
 let at=start.index+start[0].length,depth=1;
 for(;at<code.length&&depth;at++){if(code[at]==='(')depth++;else if(code[at]===')')depth--;}
 if(depth)throw Error('Native field entry has an incomplete argument list');
 const body=code.indexOf('{',at);if(body<0)throw Error('Native field entry has no body');
 const args=entry.arguments.map(a=>`${a.name}:${typeName(a.type)}`).join(',');
 return code.slice(0,start.index)+`fn ${entry.name}(${args})${entry.returnType?`->${typeName(entry.returnType)}`:''}`+code.slice(body);
}

/** Native adapter's callable pose ABI; downstream consumers do not rewrite shader text. */
export interface NativeVertexProgram {
 readonly code:string;readonly entry:string;readonly group:number;readonly declarations:readonly string[];readonly arguments:readonly string[];
 readonly position?:string;readonly instance:string;readonly entity?:string;readonly row?:string;readonly ownerField?:string;
 readonly vertex?:string;
}
export interface FieldStage {
 readonly pose?:NativeVertexProgram;
 readonly vertex:string;readonly fragment:string;readonly group:number;
 readonly ownerKind:'entity'|'producer-row'|'mixed';readonly hasUV:boolean;
 readonly resources:ReadonlyMap<number,ReadonlySet<number>>;
 /** This stage writes the face identity target (location 5). */
 readonly faces:boolean;
 /** CORNER REPLAY: the stage is drawn non-indexed (vertex_index = corner k of
  * the draw's index list from its first index) and reads the vertex id from
  * the index buffer itself (group binding 2), so face = k / 3 exactly, and
  * its source corner height from the source's corner-height table (group
  * binding 3, the soft-run map's corner heights) as a perspective-correct
  * varying. False: drawn as recorded; with faces, every fragment writes
  * FACE UNREADABLE. */
 readonly corners:boolean;
}
/** Face identity request (surface-fields.ts). faces: the pass has the rg32uint
 * target at location 5 (x face word, y source height bits). corners: replay this draw non-indexed (only when the
 * native vertex stage fetches by vertex_index and reads no vertex buffer).
 * clockwise: the pipeline's frontFace is 'cw' (front_facing is relative to it).
 * vertexStorage / vertexUniforms: the device's storage / uniform buffers a
 * vertex stage may use (the corner replay adds one uniform, the field
 * parameters, and two storage buffers, the index view and the corner
 * heights, to the native vertex stage; no texture, sampler, group or
 * dynamic binding; its fragment adds nothing over the recorded replay's
 * fragment, which already reads the same parameters); interStage:
 * its maxInterStageShaderVariables (user locations plus the fragment
 * builtins front_facing, sample_index, sample_mask, primitive_index). A
 * stage whose corner replay would not fit either budget is not a corner
 * replay (FieldStage.corners false: drawn as recorded, identity UNREADABLE). */
export interface FieldFaceIdentity {readonly faces:boolean;readonly corners:boolean;readonly clockwise:boolean;readonly vertexStorage:number;readonly vertexUniforms:number;readonly interStage:number}

/** Execute the native material's actual vertex AND fragment functions. The
 * resulting field is geometry/appearance input to construction, never a text
 * filter. Original discard, UV animation and material lighting stay executable.
 * Five targets consume exactly the core 32-byte color-attachment budget.
 */
export function fieldStage(vertexCode:string,fragmentCode:string,vertexEntry?:string,fragmentEntry?:string,emissive=false,primary=false,identity?:FieldFaceIdentity):FieldStage{
 const vr=new WgslReflect(vertexCode),fr=new WgslReflect(fragmentCode);
 const vertex=vr.entry.vertex.filter(e=>!vertexEntry||e.name===vertexEntry),fragment=fr.entry.fragment.filter(e=>!fragmentEntry||e.name===fragmentEntry);
 if(vertex.length!==1||fragment.length!==1)throw Error('Native field requires the resolved vertex and fragment entries');
 const v=vertex[0]!,f=fragment[0]!;
 const usedGroups=new Set([vr,fr].flatMap(reflection=>[...reflection.uniforms,...reflection.storage,...reflection.textures,...reflection.samplers].map(resource=>resource.group)));
 const group=[0,1,2,3].find(id=>!usedGroups.has(id));if(group===undefined)throw Error('Native field needs one free uniform bind group');
 const locations=new Set(v.outputs.filter(o=>o.locationType==='location').map(o=>Number(o.location)));
 const ownerLocation=Array.from({length:16},(_,i)=>i).find(i=>!locations.has(i));
 if(ownerLocation===undefined)throw Error('Native field has no free inter-stage source identity slot');
 if(!v.returnType)throw Error('Native vertex has no output');
 const out=members(v.returnType);
 const fields=out??[{name:'mainPosition',type:v.returnType,attributes:v.returnType.attributes}];
 const position=fields.find(m=>value(m.attributes,'builtin')==='position');
 if(!position)throw Error('Native field vertex has no clip position');
 const eid=fields.find(m=>m.name==='eid'&&typeName(m.type)==='u32');
 const row=fields.find(m=>m.name==='row'&&typeName(m.type)==='u32');
 let instance:string|undefined;
 for(const arg of v.arguments){
  if(value(arg.attributes,'builtin')==='instance_index')instance=arg.name;
  for(const member of members(arg.type)??[])if(value(member.attributes,'builtin')==='instance_index')instance=`${arg.name}.${member.name}`;
 }
 const declarations=v.arguments.map(arg=>`${attributes(arg.attributes)} ${arg.name}:${typeName(arg.type)}`);
 if(!instance){instance='mainInstance';declarations.push('@builtin(instance_index) mainInstance:u32');}
 // FACE IDENTITY. The native vertex id argument (a builtin argument or a
 // struct member) is replaced, in corner replay, by the index buffer's own
 // entry at the replayed corner; every other argument passes unchanged.
 const faces=identity?.faces===true;
 let vertexIndex:{arg:number;member?:string}|undefined;let located=false;
 for(const [k,arg]of v.arguments.entries()){
  if(value(arg.attributes,'builtin')==='vertex_index')vertexIndex={arg:k};
  if(value(arg.attributes,'location')!==undefined)located=true;
  for(const member of members(arg.type)??[]){if(value(member.attributes,'builtin')==='vertex_index')vertexIndex={arg:k,member:member.name};if(value(member.attributes,'location')!==undefined)located=true;}
 }
 const vertexStorage=new Set(v.resources.filter(resource=>resource.resourceType===1).map(resource=>`${resource.group}/${resource.binding}`)).size;
 // WebGPU uniform-buffer SLOTS of the native vertex stage: each uniform
 // buffer binding, plus each texture_external binding (an external texture
 // takes one uniform-buffer slot besides its sampled-texture and sampler
 // expansion). The corner replay adds exactly one uniform buffer and no
 // texture or sampler, so only this slot count changes; the native stage's
 // own texture and sampler expansion is already within the device limits.
 const vertexUniforms=new Set(v.resources.filter(resource=>resource.resourceType===0||(resource.resourceType===3&&typeName(resource.type)==='texture_external')).map(resource=>`${resource.group}/${resource.binding}`)).size;
 // Inter-stage budget of a corner replay: the face rides in the owner slot
 // (vec4u: owner, producer flag, face), the height takes ONE more location,
 // and the fragment needs front_facing (one more unless the native fragment
 // already reads it). Counted against the device limit with every builtin
 // the limit counts.
 const heightLocation=faces?Array.from({length:16},(_,i)=>i).find(i=>i!==ownerLocation&&!locations.has(i)):undefined;
 const fragmentIn=f.arguments.flatMap(arg=>members(arg.type)?.map(member=>member.attributes)??[arg.attributes]);
 // EXACT FIT RULE (WebGPU inter-stage validation): vertex user outputs
 // (native locations + owner + height) + ceil(clip_distances size / 4) <=
 // limit, and every location < limit - that clip cost; fragment user inputs
 // (native locations + owner + height) + the counted builtins it reads
 // (front_facing, added when absent; sample_index, sample_mask,
 // primitive_index, subgroup_invocation_id, subgroup_size) <= limit.
 const counted=new Set(['front_facing','sample_index','sample_mask','primitive_index','subgroup_invocation_id','subgroup_size']);
 const fragmentLocations=fragmentIn.filter(list=>value(list,'location')!==undefined).length,fragmentBuiltins=fragmentIn.filter(list=>counted.has(String(value(list,'builtin')))).length;
 const readsFacing=fragmentIn.some(list=>value(list,'builtin')==='front_facing');
 const clip=fields.find(field=>value(field.attributes,'builtin')==='clip_distances');
 const clipSize=clip?Number(/array<\s*f32\s*,\s*(\d+)u?\s*>/.exec(typeName(clip.type))?.[1]??NaN):0;
 const clipCost=Math.ceil(clipSize/4),interStage=identity?.interStage??0,ceiling=interStage-clipCost;
 const fits=Number.isInteger(clipCost)&&heightLocation!==undefined&&Math.max(ownerLocation,heightLocation,...locations)<ceiling&&locations.size+2+clipCost<=interStage&&fragmentLocations+2+fragmentBuiltins+(readsFacing?0:1)<=interStage;
 const corners=faces&&identity!.corners&&fits&&vertexIndex!==undefined&&!located&&vertexStorage+2<=identity!.vertexStorage&&vertexUniforms+1<=identity!.vertexUniforms;
 const ownerType=corners?'vec4u':'vec2u';
 const cornerCopies=corners?v.arguments.map((arg,k)=>k!==vertexIndex!.arg?'':vertexIndex!.member?` var mainArg${k}=${arg.name};mainArg${k}.${vertexIndex!.member}=mainVertexIndex;\n`:` let mainArg${k}=mainVertexIndex;\n`).join(''):'';
 const cornerArguments=v.arguments.map((arg,k)=>corners&&k===vertexIndex!.arg?`mainArg${k}`:arg.name);
 const cornerCorner=corners?(vertexIndex!.member?`${v.arguments[vertexIndex!.arg]!.name}.${vertexIndex!.member}`:v.arguments[vertexIndex!.arg]!.name):'';
 const callable=ordinaryFunction(vertexCode,v);
 const vsource=callable+(corners?`
struct MainFieldCornerParameters {worldFromClip:mat4x4f,extent:vec4f,info:vec4u,corner:vec4u,draw:vec4u,recorded:vec4u,window:vec4u}
@group(${group}) @binding(0) var<uniform> mainFieldCorner:MainFieldCornerParameters;
@group(${group}) @binding(2) var<storage,read> mainFieldIndices:array<u32>;
@group(${group}) @binding(3) var<storage,read> mainFieldHeights:array<u32>;
`:'')+`
struct MainFieldVertex {
 ${fields.map(field=>`${attributes(field.attributes)} ${field.name}:${typeName(field.type)},`).join('\n')}
 @location(${ownerLocation}) @interpolate(flat) mainOwner:${ownerType},${corners?`
 @location(${heightLocation}) mainHeight:vec4f,`:''}
}
@vertex fn mainFieldVertex(${declarations.join(',')})->MainFieldVertex{${corners?`
 // Corner replay: this invocation is corner k of the recorded index list
 // (non-indexed draw from vertex 0); its vertex id is that list's element
 // first + k of the bound index view (corner.x: the draw's first element
 // relative to the view's aligned start; corner.w bytes per element, u16
 // read as half of its word) plus the base vertex. The view is proven to
 // hold every element the draw reads before this draw is non-empty.
 let mainCorner=${cornerCorner};
 let mainIndexElement=mainFieldCorner.corner.x+mainCorner;
 let mainIndexWord=mainFieldIndices[select(mainIndexElement,mainIndexElement>>1u,mainFieldCorner.corner.w==2u)];
 let mainIndexValue=select(mainIndexWord,(mainIndexWord>>((mainIndexElement&1u)*16u))&0xffffu,mainFieldCorner.corner.w==2u);
 let mainVertexIndex=bitcast<u32>(bitcast<i32>(mainIndexValue)+bitcast<i32>(mainFieldCorner.corner.y));
 // Source height at this corner (info.w: the source has a corner-height
 // table of info.y corners). A corner beyond it is a draw/source mismatch:
 // the face is UNREADABLE.
 let mainHeights=mainFieldCorner.info.w!=0u;
 let mainCornerFace=select(mainCorner/3u,0xfffffffeu,mainHeights&&mainCorner>=mainFieldCorner.info.y);
 let mainCornerHeight=select(0.0,bitcast<f32>(mainFieldHeights[min(mainCorner,max(mainFieldCorner.info.y,1u)-1u)]),mainHeights);
${cornerCopies.slice(0,-1)}`:''}
 let native=${v.name}(${cornerArguments.join(',')});
 // Standard material output carries BOTH ECS and procedural rows. The eid
 // sentinel is per invocation, not a shader-wide ownership classification.
 let mainSourceProducer=${eid?`native.${eid.name}==0xffffffffu`:'true'};
 let mainSourceRow=${row?`native.${row.name}`:instance};
 let mainSourceOwner=${eid?`select(native.${eid.name},mainSourceRow,mainSourceProducer)`:'mainSourceRow'};
 return MainFieldVertex(${fields.map(field=>out?`native.${field.name}`:'native').join(',')},${corners?'vec4u':'vec2u'}(mainSourceOwner,select(0u,0x80000000u,mainSourceProducer)${corners?',mainCornerFace,0u),vec4f(mainCornerHeight,vec3f(vec3u(mainCorner%3u)==vec3u(0u,1u,2u)))':')'});
}
`;
 const inputs:{name:string;type:TypeInfo;attributes:Attributes;original:string}[]=[],arguments_:string[]=[];
 for(const arg of f.arguments){
  const fields=members(arg.type);
  if(fields){const args:string[]=[];for(const member of fields){const name=`main_${arg.name}_${member.name}`;inputs.push({name,type:member.type,attributes:member.attributes,original:member.name});args.push(`input.${name}`);}arguments_.push(`${typeName(arg.type)}(${args.join(',')})`);}
  else{const name=`main_${arg.name}`;inputs.push({name,type:arg.type,attributes:arg.attributes,original:arg.name});arguments_.push(`input.${name}`);}
 }
 let fragPosition=inputs.find(input=>value(input.attributes,'builtin')==='position')?.name;
 if(!fragPosition){fragPosition='mainPosition';inputs.push({name:fragPosition,type:position.type,attributes:[{name:'builtin',value:'position'}],original:'position'});}
 const normal=inputs.find(input=>input.original==='worldNormal'&&/^vec3/.test(typeName(input.type)));
 const uv=inputs.find(input=>input.original==='uv'&&/^vec2/.test(typeName(input.type)));
 const returnFields=f.returnType?members(f.returnType):undefined;
 const color=returnFields?.find(member=>String(value(member.attributes,'location'))==='0');
 const directColor=f.returnType&&!returnFields&&String(value(f.returnType.attributes,'location'))==='0';
 const depth=returnFields?.find(member=>value(member.attributes,'builtin')==='frag_depth');
 const sampleMask=returnFields?.find(member=>value(member.attributes,'builtin')==='sample_mask');
 if(!color&&!directColor)throw Error('Native field fragment has no color output');
 // The face word: corner replay writes face (bits 0..27) | bit 31 when the
 // triangle is drawn counter-clockwise on the screen (front_facing relative
 // to the pipeline's own frontFace); any other draw writes UNREADABLE.
 let frontFacing=inputs.find(input=>value(input.attributes,'builtin')==='front_facing')?.name;
 if(corners&&!readsFacing){frontFacing='mainFrontFacing';inputs.push({name:frontFacing,type:{getTypeName:()=>'bool'} as unknown as TypeInfo,attributes:[{name:'builtin',value:'front_facing'}],original:'front_facing'});}
 const faceWord=!faces?'':corners?`,vec2u(select((input.mainOwner.z&0x0fffffffu)|select(0u,0x80000000u,${identity!.clockwise?'!':''}input.${frontFacing}),0xfffffffeu,input.mainOwner.z==0xfffffffeu),0xffffffffu)`:',vec2u(0xfffffffeu,0xffffffffu)';
 const faceOff=faces?',vec2u(0xfffffffeu,0xffffffffu)':'';
 const fsource=ordinaryFunction(fragmentCode,f)+`
struct MainFieldParameters {worldFromClip:mat4x4f,extent:vec4f,info:vec4u${corners?',corner:vec4u,draw:vec4u,recorded:vec4u,window:vec4u':''}}
@group(${group}) @binding(0) var<uniform> mainField:MainFieldParameters;
 ${primary&&emissive?'@group('+group+') @binding(1) var<storage,read_write> mainCoverage:array<atomic<u32>>;':''}
struct MainFieldInput {
 ${inputs.map(input=>`${attributes(input.attributes)} ${input.name}:${typeName(input.type)},`).join('\n')}
 @location(${ownerLocation}) @interpolate(flat) mainOwner:${ownerType},${corners?`
 @location(${heightLocation}) mainHeight:vec4f,`:''}
}
struct MainFieldOutput {
 @location(0) depth:f32,
 @location(1) normal:vec2f,
 @location(2) uv:vec2f,
 @location(3) owner:vec2u,
 @location(4) radiance:vec4f,${faces?`
 @location(5) face:vec2u,`:''}
 ${depth?'@builtin(frag_depth) nativeDepth:f32,':''}
 ${sampleMask?'@builtin(sample_mask) nativeSampleMask:u32,':''}
}
fn mainFieldWorld(position:vec4f)->vec3f{
 let clip=vec4f(position.xy/mainField.extent.xy*vec2f(2,-2)+vec2f(-1,1),position.z,1);
 let p=mainField.worldFromClip*clip;if(abs(p.w)<1e-20){return vec3f(0);}return p.xyz/p.w;
}
fn mainFieldOct(value:vec3f)->vec2f{
 let n=value/max(dot(abs(value),vec3f(1)),1e-20);
 return select((vec2f(1)-abs(n.yx))*select(vec2f(-1),vec2f(1),n.xy>=vec2f(0)),n.xy,n.z>=0);
}
@fragment fn mainFieldFragment(input:MainFieldInput)->MainFieldOutput{
 let world=mainFieldWorld(input.${fragPosition});
 let geometricNormal=cross(dpdx(world),dpdy(world));
 let native=${f.name}(${arguments_.join(',')});
 let color=vec4f(${color?`native.${color.name}`:'native'});
 ${primary&&emissive?`// Coverage has a separate bitset: native RGB/alpha and blend remain real.
 if(max(color.r,max(color.g,color.b))>.05){
  let mainPixel=vec2u(input.${fragPosition}.xy);
  let mainBit=mainPixel.y*u32(mainField.extent.x)+mainPixel.x;
  atomicOr(&mainCoverage[1u+(mainBit>>5u)],1u<<(mainBit&31u));
 }
 return MainFieldOutput(0.0,vec2f(0),vec2f(0),vec2u(0),color${faceOff}${depth?`,native.${depth.name}`:''}${sampleMask?`,native.${sampleMask.name}`:''});
 ` : emissive?`// EMISSIVE (an additive draw: tone2 particles). Coverage only: the
 // pipeline writes the radiance alpha (+4) and nothing else.
 if(max(color.r,max(color.g,color.b))<=.05){discard;}
 return MainFieldOutput(0.0,vec2f(0),vec2f(0),vec2u(0),vec4f(0,0,0,4)${faceOff}${depth?`,native.${depth.name}`:''}${sampleMask?`,native.${sampleMask.name}`:''});`:`if(color.a<=0){discard;}
 return MainFieldOutput(${depth?`native.${depth.name}`:`input.${fragPosition}.z`},mainFieldOct(${normal?`input.${normal.name}`:'geometricNormal'}),${corners?'input.mainHeight.yz':uv?`input.${uv.name}`:'vec2f(0)'},vec2u(mainField.info.x|input.mainOwner.y,input.mainOwner.x),color${faceWord}${depth?`,native.${depth.name}`:''}${sampleMask?`,native.${sampleMask.name}`:''});`}
}
`;
 const resources=new Map<number,Set<number>>();
 for(const entry of [new WgslReflect(vsource).entry.vertex.find(e=>e.name==='mainFieldVertex')!,new WgslReflect(fsource).entry.fragment.find(e=>e.name==='mainFieldFragment')!])for(const resource of entry.resources){const bindings=resources.get(resource.group)??new Set<number>();bindings.add(resource.binding);resources.set(resource.group,bindings);}
 return {vertex:vsource,fragment:fsource,group,ownerKind:eid?'mixed':'producer-row',hasUV:!!uv,resources,faces,corners,
  pose:{code:callable,entry:v.name,group,declarations,arguments:v.arguments.map(a=>a.name),position:out?position.name:undefined,instance,entity:eid?.name,row:row?.name,
   vertex:vertexIndex?`${v.arguments[vertexIndex.arg]!.name}${vertexIndex.member?'.'+vertexIndex.member:''}`:undefined}};
}
