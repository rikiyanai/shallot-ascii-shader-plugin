// Current projected evidence only. Bit j denotes a fully visible horizontal
// interval of the requested length starting at x + j in this scanline.
export const curveSupport = `
struct RimContact {owner:vec2u, clearance:f32, starts:u32}
// A straight member of uniform thickness already has its ordinary spelling.
// In the same visible member, look for a connected widening beyond both
// measured edges of the crossing. A tilted or broken continuation is not one.
fn hasWidening(side:i32,other:i32,step:i32,upper:i32,lower:i32,owner:vec2u)->bool{
 let width=abs(other-side);
 for(var j=width*3/8;j<=width*5/8;j++){
  let x=side+j*step;
  if(any(textureLoad(owners,vec2i(x,upper),0).xy!=owner)||
     any(textureLoad(owners,vec2i(x,lower),0).xy!=owner)){continue;}
  var y=upper+1;
  while(y<lower&&all(textureLoad(owners,vec2i(x,y),0).xy==owner)){y++;}
  if(y==lower){return true;}
 }
 return false;
}
fn rimContact(side:i32,other:i32,step:i32,y:i32,axis:i32,x:i32,length:i32,key:vec2u)->RimContact{
 let size=vec2i(view.extent.xy);
 let first=side-step*2;
 if(min(first,other)<0||max(first,other)>=size.x||y<4||y+4>=size.y){return RimContact();}
 let bar=textureLoad(owners,vec2i(first,y),0).xy;
 if(all(bar==key)||all(bar==vec2u(0))){return RimContact();}
 // A long through-stroke is a separate feature, not an end inside the rim.
 let far=vec2i(side+(other-side)*2/3,y);
 if(all(textureLoad(owners,far,0).xy==bar)||all(textureLoad(owners,vec2i(other,y),0).xy==bar)){return RimContact();}
 var prior=0.;var visible=0;var over=0;var hidden=0;
 var top=y;var bottom=y;
 var contact=RimContact(bar,0.,0u);
 let stop=step*(x-side)+select(0,8+length-1,step==1);
 for(var k=-2;k<=stop;k++){
  let p=vec2i(side+step*k,y);let z=textureLoad(depthField,p,0);
  if(any(textureLoad(owners,p,0).xy!=bar)){
   // A nearer pin can interrupt the stroke but cannot support ink itself.
   hidden++;visible=0;
   if(hidden>4||z<=prior){break;}
   continue;
  }
  prior=z;visible++;
  if(k>=0&&k<7&&over<2){
   // Walk to the actual edges of this thin foreground member. Sampling
   // at a fixed offset confuses unrelated spokes with the rim as it turns.
   var upper=p;var lower=p;var front=z;let ey=vec2i(0,1);
   for(var j=0;j<4;j++){
    if(all(textureLoad(owners,upper,0).xy==bar)){front=max(front,textureLoad(depthField,upper,0));upper-=ey;}
    if(all(textureLoad(owners,lower,0).xy==bar)){front=max(front,textureLoad(depthField,lower,0));lower+=ey;}
   }
   if(all(textureLoad(owners,upper,0).xy==key)&&all(textureLoad(owners,lower,0).xy==key)){
    let gap=front-max(textureLoad(depthField,upper,0),textureLoad(depthField,lower,0));
    if(gap>0.&&abs(upper.y+lower.y-2*axis)<=4){over++;contact.clearance=gap;top=min(top,upper.y);bottom=max(bottom,lower.y);}
   }
  }
  let bit=p.x-select(0,length-1,step>0)-x;
  if(over>=2&&visible>=length&&bit>=0&&bit<=8){contact.starts|=1u<<u32(bit);}
 }
 if(contact.starts!=0u&&!hasWidening(side,other,step,top,bottom,bar)){return RimContact();}
 return contact;
}
// Check both support points independently against the same exposed rim.
fn rimEndpoints(mask:u32,x:i32,y:i32,length:i32,key:vec2u)->u32{
 var valid=0u;
 for(var shifts=mask;shifts!=0u;shifts&=shifts-1u){
  let k=firstTrailingBit(shifts);let start=x+i32(k);
  var l=false;var r=false;
  for(var j=0;j<=6;j+=2){
   let p=vec2i(start,y-j);
   l=l||all(textureLoad(owners,p,0).xy==key);
   r=r||all(textureLoad(owners,p+vec2i(length-1,0),0).xy==key);
   if(l&&r){valid|=1u<<k;break;}
  }
 }
 return valid;
}
`;
