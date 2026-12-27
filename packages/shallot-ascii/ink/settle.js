// Rows agree with their neighbours and become the list of marks to draw.
import { id, indices } from './font.js';
import { pointShader } from './text-details.js';
export const settle = `// Admission resolves curve ownership and spacing before neighboring rows
// share history. It publishes current members, never settled positions.
@compute @workgroup_size(1) fn admit(@builtin(workgroup_id) group:vec3u){
 let row=group.x;
 if(row>=view.extent.w){return;}
 planRow(row);
 regions[(row+1u)*view.extent.z*24u-1u]=vec2u(lengthOfRun,0u);
 publishAdmittedUprights(row,lengthOfRun);
}
var<workgroup> rowLength:u32;
const supportLanes=32u;
const rowLanes=2u*supportLanes;
var<workgroup> offsets:array<u32,rowLanes>;
var<workgroup> blockStart:u32;
fn entryEnd(info:u32)->u32{
 let g=info>>16u;
 if(g>=32768u){return (info&65535u)+wordWidth(g&32767u);}
 return (info&65535u)+font[g*20u];
}
// The first and the last cell may offer a longer mark. The row is solved and
// remembered without it. It takes the place of its own cell's marks only if the
// free space there holds it with native blanks, so no other mark ever moves.
fn ownMarks(row:u32,last:bool)->u32{
 let base=row*view.extent.z*24u;let tile=row*view.extent.z+select(0u,view.extent.z-1u,last);
 var n=0u;
 for(;n<lengthOfRun&&n<2u;n++){
  let index=base+2u*select(n,lengthOfRun-1u-n,last);let seed=regions[index+1u].y;
  if(regions[index].x>=0x80000000u||seed==0u||(seed>>31u)!=0u||(seed-1u)/2u!=tile){break;}
 }
 return n;
}
fn widenEnd(row:u32,last:bool,own:u32){
 let cols=view.extent.z;let base=row*cols*24u;let c=select(0u,cols-1u,last);
 let offer=(history[linkCell(row*cols+c,false)].z>>16u)&31u;let fit=spans[row*cols+c].xy&vec2u(65535u);let x=c*16u;
 if(offer<9u||offer>11u||own!=countOneBits(u32(fit.x!=0u)|(u32(fit.y!=0u)<<1u))||x+16u>view.extent.x||lengthOfRun+1u>=cols*11u){return;}
 let mark=x|(vec3u(${id('─')},${id('＿')},${id('￣')})[offer-9u]<<16u);let rest=lengthOfRun-own;
 if(last){
  var left=0u;if(rest>0u){left=entryEnd(regions[base+2u*(rest-1u)].x);}
  if(left>x||!nativeGap(x-left)){return;}
  regions[base+2u*rest].x=mark;
 }else{
  if(rest>0u){let right=regions[base+2u*own].x&65535u;if(right<16u||!nativeGap(right-16u)){return;}}
  if(own==0u){for(var j=rest;j>0u;j--){regions[base+2u*j].x=regions[base+2u*(j-1u)].x;}}
  if(own==2u){for(var j=1u;j<=rest;j++){regions[base+2u*j].x=regions[base+2u*(j+1u)].x;}}
  regions[base].x=mark;
 }
 lengthOfRun=rest+1u;
}
// Each lane owns the gap before one settled stroke or word. The last
// lane with work on the row handles the open interval at the viewport.
@compute @workgroup_size(rowLanes) fn rows(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let row=group.x;
 let cols=view.extent.z;
 let base=row*cols*24u;
 // Contour layout and receiver support read the same immutable spans
 // and write disjoint row scratch. Separate lane groups can build both
 // concurrently. After publication all lanes place gaps in reading order.
 if(lane>=supportLanes){
  for(var c=lane-supportLanes;c<cols;c+=supportLanes){supportColumn(row,c);}
 }else if(lane==0u){
  lengthOfRun=regions[(row+1u)*cols*24u-1u].x;
  let first=ownMarks(row,false);let end=ownMarks(row,true);
  solveLine(row);widenEnd(row,false,first);widenEnd(row,true,end);rowLength=lengthOfRun;
 }
 storageBarrier();
 let n=workgroupUniformLoad(&rowLength);
 for(var batch=0u;batch<=n;batch+=rowLanes){
  let j=batch+lane;
  var gap=vec3u(0);
  var glyph=0u;var x=view.extent.x;var length=0u;
  if(j<=n){
   var left=0u;
   if(j>0u){left=entryEnd(regions[base+2u*(j-1u)].x);}
   if(j<n){
    let info=regions[base+2u*j].x;
    x=info&65535u;glyph=info>>16u;length=1u;
    if(glyph>=32768u){length=font[wordStart(glyph&32767u)+1u];}
   }
   gap=passage(left,x,row,j==n);
  }
  // A single allocation preserves native reading order across all lanes.
  offsets[lane]=gap.z+length;
  workgroupBarrier();
  if(lane==0u){
   var total=0u;
   for(var k=0u;k<rowLanes;k++){let count=offsets[k];offsets[k]=total;total+=count;}
   blockStart=atomicAdd(&command[1],total);
  }
  workgroupBarrier();
  var dst=blockStart+offsets[lane];
  for(var k=0u;k<gap.y;k++){
   let rec=regions[gap.x+2u*k];
   let g=rec.y>>4u;
   for(var m=0u;m<(rec.y&15u);m++){
    marks[dst]=Mark(rec.x+m*font[g*20u],row,g,select(0x111111u,0xfe111111u,view.fog.w>0.));dst++;
   }
  }
  if(j<n){
   if(glyph<32768u){marks[dst]=Mark(x,row,glyph,0x111111u);}
   else{
    let begin=wordStart(glyph&32767u)+2u;
    for(var m=0u;m<length;m++){
     let g=font[begin+m];marks[dst+m]=Mark(x,row,g,0x111111u);x+=font[g*20u];
    }
   }
  }
  workgroupBarrier();
 }
}
@compute @workgroup_size(64) fn lettering(@builtin(global_invocation_id) gid:vec3u){
 if(gid.x*2u>=arrayLength(&labels)){return;}
 let check=labels[gid.x*2u+1u];
 if(check.glyph!=0u&&depthAt(vec2i(i32(check.x),i32(check.row)))>bitcast<f32>(check.glyph)*1.01){return;}
 marks[atomicAdd(&command[1],1u)]=labels[gid.x*2u];
}
${pointShader(indices.get('·'))}
`;
