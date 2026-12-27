/** FL-4918: completed P5 rows are the shared paint/export interface. */
import { type NativeWhitespacePolicy } from './native-whitespace.ts';
/** Opaque near-black foregrounds resolve to the page's default ink in
 * True Text. Testing every channel works for both RGBA and BGRA exports. */
export declare function isDefaultTextInk(packed: number): boolean;
export declare const ROW_PITCH: 17;
export declare const FONT_PX: 16;
export declare const FULL_SPACE: 12288;
export declare const HALF_SPACE: 32;
/** Operator-selectable placement; scene, structure and vocabulary stay shared. */
export type PresentationMode = 'text' | 'floating';
/** Character flag 16: a glyph the composition visibility decision occluded
 * behind a nearer run in a 'floating' presentation. Its record stays exact;
 * it is not displayed. Occlusion is decided by the shared P5 composition
 * pipeline (membership/visibility), never by a separate suppression path.
 * Consumers measuring visible glyphs (overlap, coverage) must skip it. */
export declare const OCCLUDED_FLAG: 16;
/** Character flag 32: a glyph the realizer left out of this frame's layout
 * because the latest surface readback had it clearly hidden. It is shown
 * only if the current frame's visibility test finds it visible AND its ink
 * meets no laid-out ink (realize-gpu.ts, before raster); otherwise it is not
 * displayed (OCCLUDED in the verdict). No glyph can overlap another. */
export declare const PROVISIONAL_FLAG: 32;
export type TextCharacter = readonly [
    codepoint: number,
    x: number,
    y: number,
    advance: number,
    flags: number,
    foreground: number,
    background: number
];
export interface TextFontExtension {
    kind: 'godot_grass';
    sha256: string;
    source_sha256: string;
    url: string;
    codepoints: readonly number[];
    font_px: 16;
    advance_px: 8;
}
/** A composed native drawing, not a source mark or solver partition.
 * Members reference the current candidate page slots. drawing, when present,
 * owns their retained spelling/spacing; (keyframe,id) owns lifetime identity. */
export interface TextComposition {
    id: number;
    origin_px: readonly [number, number];
    translation_px: readonly [number, number];
    members: readonly number[];
    /** Birth frame plus id is the persistent identity, not the current row slot. */
    keyframe?: number;
    /** Retained native characters, ordered exactly like members. No glyph has
     * its own transform: translation_px applies to this entire drawing. */
    drawing?: readonly TextCharacter[];
    /** 'reconciled' (FL-4918 attempt 328): the retained drawing and identity
     * survived a local membership change (members joined or left). */
    transition?: 'retained' | 'new' | 'membership' | 'deformation' | 'page_boundary' | 'collision' | 'settled' | 'rekeyed' | 'reconciled';
    /** FL-4918 attempt 332: on a 'membership' re-key, the reconciliation clause
     * that failed. A failed reconciliation is an unresolved correspondence case,
     * not an authored keyframe; it is exported so it is never silent. */
    reconcileFailure?: 'member_limit' | 'row_tolerance' | 'page' | 'advance_overlap' | 'illegal_gap' | 'half_space_run' | 'no_continuing_sample';
    /** Historical schema (lane-A harness era): a floating run whose glyphs
     * carry OCCLUDED_FLAG named the occluding run (group id) and the clause
     * that decided the pair. No producer writes it after the Phase 2
     * replacement: occlusion is expressed by composition membership, and a
     * layout collision that cannot be solved legally is exported as a
     * 'collision' transition with its partner, never as a hidden suppression.
     * Retained for export-schema compatibility; never inferred when absent. */
    suppressedBy?: {
        id: number;
        clause: 'page' | 'solid_nearer' | 'incumbent' | 'nearer' | 'source_key' | 'slot';
    };
    /** FL-4918 finding 2: on a True Text 'collision' re-key, what the colliding
     * partner was this frame: another translated proposal, or a component that
     * itself re-keyed (named by its own transition). Recorded at the decision. */
    collisionPartner?: 'proposal' | 'new' | 'membership' | 'deformation' | 'page_boundary' | 'collision' | 'settled' | 'rekeyed' | 'reconciled';
    /** 'actual': decided against the partners' actual representations;
     * 'conservative': only the closing round's partner-native test decided it. */
    collisionRound?: 'actual' | 'conservative';
}
export interface TextFrame {
    schema: 'true_ff.text_frame.v1';
    frame: number;
    engine_frame: number;
    row_pitch_px: typeof ROW_PITCH;
    page_shift_px: readonly [number, number];
    font_sha256: string;
    /** Explicit replay contract. Preformatted text preserves ordinary spaces;
     * absence retains the existing constrained whitespace behavior. */
    whitespace?: NativeWhitespacePolicy;
    /** Explicit operator-approved glyph extension; never attributed to Saitamaar. */
    font_extensions?: readonly TextFontExtension[];
    /** Current legal candidate page. In positioned_runs this is NOT the final
     * drawing: consumers must use compositionCharacters/displayCharacters. */
    chars: readonly TextCharacter[];
    composition?: {
        kind: 'keyframe' | 'retained';
        keyframe: number;
        groups: readonly TextComposition[];
    };
    raster: {
        origin_px: readonly [number, number];
        scale: 1;
        size_px: readonly [number, number];
    };
    page: {
        extent_px: readonly [number, number];
        full_advance_px: 11;
        glyph_only: boolean;
        /** rows[r] = [end of last character, RGBA paper cells past that end].
         * Each cell spans 11 px, clipped at page width. These are NOT codepoints. */
        rows: readonly (readonly [number, readonly number[]])[];
    };
    export?: {
        dropped_frames: number;
        source_revision: string;
        /** Display verdicts of the frame's records (realize-gpu.ts): shown, hidden by the scene, provisional glyphs blocked by laid-out ink. */
        display_verdicts?: {
            shown: number;
            scene_hidden: number;
            provisional_blocked: number;
            crossing_break?: number;
        };
    };
    /** Display honesty. Marks move only with the run they belong to. In motion, intact runs
     * translate continuously in both axes with their features; no glyph moves
     * apart from its run; no fragments or overlaps; stationary compositions
     * (or selected keyframes) are exact text. Retained compositions preserve
     * their native drawing and declare the shared translation explicitly. */
    presentation?: {
        kind: 'exact_text' | 'positioned_runs' | 'floating';
    };
}
/** Validation never inserts positions/spaces to conceal a non-text row. */
export declare function validateTextFrame(frame: TextFrame, advances: ReadonlyMap<number, number>): void;
export declare function plainText(frame: TextFrame, nativeRows?: readonly string[]): string;
/** Native drawing before the ONE shared translation for each composition. */
export declare function compositionCharacters(frame: TextFrame): TextCharacter[];
/** Exact display/export reconstruction, including the GPU's float32 addition.
 * Page shift is separate and shared by paper, HUD and all compositions. */
export declare function displayCharacters(frame: TextFrame): TextCharacter[];
/** One shared presentation decision for both production modes (FL-4918 Phase
 * 2): the label is a function of the frame, not a second pipeline. A frame
 * whose display reconstruction equals its native rows is exact text — even
 * in 'floating' mode at rest (a stationary composition is exact text; stopping
 * input is not an articulation event and never causes snapback). A translated
 * frame is 'positioned_runs' in True Text (exact-text keyframe plus intact-run
 * in-betweens) and 'floating' in Floating presentation (continuous positioned
 * runs). The export always carries the positioning metadata; paint reads the
 * same records, so export == rendered holds in every label. */
export declare function presentationKindFor(mode: PresentationMode, frame: TextFrame): NonNullable<TextFrame['presentation']>['kind'];
/** Paint == export (FL-4918 Phase 2 export contract): the P6 painted records
 * (display positions after positioned-run offsets, in export order) must
 * agree with displayCharacters(frame) glyph for glyph. Records carrying
 * OCCLUDED_FLAG are not displayed and are skipped on both sides; everything
 * else compares exactly (positions are float32 on both sides). Throws on the
 * first mismatch; production-path tests call this on real constructions. */
export declare function assertPaintEqualsExport(frame: TextFrame, painted: readonly TextCharacter[]): void;
/** An ordinary proportional-text serialization of ONE complete composition.
 * Its only positioning metadata is the returned origin plus the composition's
 * shared translation. Row offsets are actual legal whitespace, not CSS gaps. */
export declare function nativeCompositionRows(group: TextComposition, policy?: NativeWhitespacePolicy): {
    origin_px: readonly [number, number];
    rows: readonly (readonly TextCharacter[])[];
};
export declare function rgbaCss(value: number): string;
