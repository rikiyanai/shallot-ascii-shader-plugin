/** Rest positions closer than this on every axis are one welded vertex. It is
 * the same bound the contact groups and the relation shader use (`same`). */
export const SOURCE_WELD_TOLERANCE=1e-6;

/** Welded vertex identity: vertex -> the lowest original index whose rest
 * position matches within the tolerance on every axis. Original indices stay
 * the addresses; this only says which of them are the same point, so a mesh
 * exported as triangle soup (three private indices per triangle) regains the
 * adjacency its positions describe. A hash grid of representatives, expected
 * O(n); deterministic (index order, lowest match). Compile time only. */
export function weldSourceVertices(positions:ArrayLike<number>,tolerance=SOURCE_WELD_TOLERANCE):Uint32Array{
  const count=Math.floor(positions.length/3),weld=new Uint32Array(count),chain=new Int32Array(count).fill(-1),heads=new Map<number,number>();
  const inverse=1/(tolerance*2);
  // Cells are two tolerances wide, so a match lies in at most two cells per
  // axis. The hash only buckets; equality is always the position test below.
  const hash=(x:number,y:number,z:number)=>Math.imul(x|0,73856093)^Math.imul(y|0,19349663)^Math.imul(z|0,83492791);
  for(let v=0;v<count;v++){
    const x=positions[v*3]!,y=positions[v*3+1]!,z=positions[v*3+2]!;
    const x0=Math.floor((x-tolerance)*inverse),x1=Math.floor((x+tolerance)*inverse),y0=Math.floor((y-tolerance)*inverse),y1=Math.floor((y+tolerance)*inverse),z0=Math.floor((z-tolerance)*inverse),z1=Math.floor((z+tolerance)*inverse);
    let found=-1;
    for(let i=x0;i<=x1;i++)for(let j=y0;j<=y1;j++)for(let k=z0;k<=z1;k++)
      for(let at=heads.get(hash(i,j,k))??-1;at>=0;at=chain[at]!)
        if((found<0||at<found)&&Math.abs(positions[at*3]!-x)<=tolerance&&Math.abs(positions[at*3+1]!-y)<=tolerance&&Math.abs(positions[at*3+2]!-z)<=tolerance)found=at;
    if(found>=0){weld[v]=found;continue;}
    weld[v]=v;const key=hash(Math.floor(x*inverse),Math.floor(y*inverse),Math.floor(z*inverse));
    chain[v]=heads.get(key)??-1;heads.set(key,v);
  }
  return weld;
}
