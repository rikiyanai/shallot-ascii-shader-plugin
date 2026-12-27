export declare const through: string;
/** One triangle over the whole picture. */
export declare const page = "@vertex fn page(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{return vec4f(f32(i&1u)*4-1,f32(i>>1u)*4-1,0,1);}";
export declare const glassEdges: string;
/** A line never writes its depth, and a solid always does. */
export declare const glassPasses: readonly [{
    readonly entry: 'rim';
    readonly depth: false;
}, {
    readonly entry: 'round';
    readonly depth: true;
}];
