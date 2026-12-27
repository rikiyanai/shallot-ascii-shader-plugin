/** Actual proportional-text whitespace, including the surrounding scalar
 * state. An internal gap after a padded glyph cannot pretend its trailing
 * half-space did not exist. Full spaces reset that consecutive-half state. */
export type NativeWhitespacePolicy = 'constrained' | 'preformatted';
export declare function nativeSpacePlan(gap: number, previousHalf?: number, leading?: boolean, followingHalf?: boolean, policy?: NativeWhitespacePolicy): {
    full: number;
    half: number;
} | undefined;
/** Deterministic legal scalar spelling; never invents a gap or moves ink. */
export declare function nativeSpaceCodes(gap: number, previousHalf?: number, leading?: boolean, followingHalf?: boolean, policy?: NativeWhitespacePolicy): readonly number[] | undefined;
/** The live GPU uses this SAME two-half midrow contract, not the stricter
 * AAHub web-board collapsing rule. Return(-1,-1) when no scalar spelling exists. */
export declare const NATIVE_WHITESPACE_WGSL = "\nfn nativeSpacePlan(gap: i32, previousHalf: i32, leading: bool, followingHalf: bool) -> vec2<i32> {\n  if (gap < 0 || previousHalf < 0 || previousHalf > 2) { return vec2(-1); }\n  let maximum = gap / 11; let residue = gap % 5;\n  if (maximum < residue) { return vec2(-1); }\n  let full = maximum - (maximum - residue) % 5; let half = (gap - full * 11) / 5;\n  let initial = select(2 - previousHalf, 0, leading);\n  let capacity = initial + 2 * full - select(0, 1, followingHalf);\n  if (half > capacity || (leading && full == 0 && followingHalf)) { return vec2(-1); }\n  return vec2(full, half);\n}\nfn reach(g: i32, leading: bool) -> bool { return nativeSpacePlan(g, 0, leading, false).x >= 0; }\n";
