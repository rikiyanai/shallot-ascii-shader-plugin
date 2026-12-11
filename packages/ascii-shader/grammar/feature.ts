export function stairSpelling(rising:boolean,width:number,adv:(ch:string)=>number):string[]{
  if(width<18)return[rising?'／':'＼'];
  if(width<30)return rising?['_','／']:['＼','､'];
  // Low-left '＿' rising to high-right '´'; a line falling to the right uses
  // the mirrored spelling (row reversed, '´'->'｀', ','->'､').  The widest
  // whole word (at most nine glyphs) that fits the row's interval is kept.
  const rows=['＿,-´','＿,.-´','＿,.-‐´','＿_,.-‐´','＿_,..-‐´','＿_,.--‐´','＿_,.--‐‐´'];
  const swap:Record<string,string>={'´':'｀',',':'､'};
  let best=[...rows[0]!];
  for(const row of rows){const chars=[...row];if(chars.reduce((n,ch)=>n+adv(ch),0)>width+2)break;best=chars;}
  return rising?best:best.reverse().map(ch=>swap[ch]??ch);
}
