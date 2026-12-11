import type {NativeGlyph} from './native-page.ts';

/** An authored text source has its own lifetime; it is not a triangle mesh or a texture to OCR: the field leaves
 * the engine's text quads out (surface-fields.ts) and the page draws the string as native text. */
export interface NativeLabel {
 readonly id:string;readonly reference:number;readonly text:string;
 readonly anchor:readonly [number,number,number];readonly pivot:readonly [number,number];
 readonly justify:number;readonly maxEmWidth:number;readonly depthBias:number;
 readonly opacity:number;readonly color:number;readonly camera:string;
}
/** Native paper is white, so neutral authored UI text keeps the existing
 * readable-ink adaptation. A meaningful authored hue, however, is already a
 * foreground choice and must not be converted to a brown/gray luminance.
 * Near-neutral UI colours are included in the adaptation band; this is a
 * colour-space rule, not a scene/effect special case. */
const NEUTRAL_CHROMA_LIMIT=0.1*255;
export function nativeLabelForeground(color:number,opacity:number):number{
 const value=Math.round(color)>>>0,rgb=[value>>>16&255,value>>>8&255,value&255],chroma=Math.max(...rgb)-Math.min(...rgb);
 const luminance=(rgb[0]!*.2126+rgb[1]!*.7152+rgb[2]!*.0722)/255;
 const gain=chroma<=NEUTRAL_CHROMA_LIMIT&&luminance>.25?.25/luminance:1;
 const ink=rgb.map(c=>Math.round(c*gain));
 return ((Math.round(Math.max(0,Math.min(1,opacity))*255)<<24)|ink[2]!<<16|ink[1]!<<8|ink[0]!)>>>0;
}
/** Whole-word native layout from the live source; unsupported scalars reject the whole label. */
export function residentLabelGlyphs(labels:readonly NativeLabel[],glyphs:readonly NativeGlyph[]):{words:Uint32Array;anchors:Float32Array;count:number}{
 const font=new Map(glyphs.map((g,i)=>[g.text,[i,g.advance] as const]));
 const words:number[]=[],anchors:number[]=[];
 for(const label of labels){
  if([...label.text].some(c=>c!=='\n'&&c!=='\r'&&!font.has(c)))continue;
  const maxWidth=Number.isFinite(label.maxEmWidth)?Math.max(16,label.maxEmWidth*16):Infinity,lines:string[]=[];
  for(const explicit of label.text.replace(/\r\n?/g,'\n').split('\n')){
   let line='',width=0;
   for(const word of explicit.match(/\S+\s*|\s+/gu)??['']){
    const advance=[...word].reduce((sum,c)=>sum+font.get(c)![1],0);
    if(line&&width+advance>maxWidth){lines.push(line);line='';width=0;}
    line+=word;width+=advance;
   }
   lines.push(line);
  }
  const widths=lines.map(line=>[...line].reduce((sum,c)=>sum+font.get(c)![1],0)),width=Math.max(...widths),foreground=nativeLabelForeground(label.color,label.opacity);
  const origin=Math.round(label.anchor[0]-width*label.pivot[0]),top=Math.round((label.anchor[1]-lines.length*17*label.pivot[1])/17);
  for(const [r,line]of lines.entries()){
   let x=origin+Math.round((width-widths[r]!)*(label.justify===1?.5:label.justify===2?1:0));
   for(const c of line){
    const [address,advance]=font.get(c)!;
    if(glyphs[address]!.points.length&&top+r>=0){
     words.push(x>>>0,(top+r)|(advance<<16),address,foreground);anchors.push(label.anchor[0],label.anchor[1],label.anchor[2],label.depthBias);
    }
    x+=advance;
   }
  }
 }
 return {words:new Uint32Array(words),anchors:new Float32Array(anchors),count:words.length/4};
}
