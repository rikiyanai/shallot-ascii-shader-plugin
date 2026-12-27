// The segments behind the engine's lines: drawLine and drawWireBox of this
// frame, and the assets that Gizmo entities show.
import { after, append, engine } from './engine-source.mjs';

const visitor = `
// Assets store width 0 with drawLine and drawWireBox; their width belongs to the
// Gizmo. Such lines are not visited, so one look at the asset is enough
// until it changes, and its entities need no pose.
const drawableAssets = new WeakMap<SegmentState, { revision: number; drawable: boolean }>();
function hasDrawableLine(segments: SegmentState): boolean {
    let known = drawableAssets.get(segments);
    if (!known || known.revision !== segments.revision) {
        let drawable = false;
        for (let i = 0; i < segments.count && !drawable; i++) drawable = !(segments.f32[i * SEGMENT_FLOATS + 3]! <= 0);
        drawableAssets.set(segments, (known = { revision: segments.revision, drawable }));
    }
    return known.drawable;
}
export function visitLineSources(world: World, mask: number, visit: (eid: number, state: SegmentState, count: number, stride: number, pose?: Float32Array) => void): void {
    const live = segmentState(world);
    if (live.publishedCount) visit(0, live, live.publishedCount, SEGMENT_FLOATS);
    const sprites = world.storage(Gizmo), assets = world.resource(gizmoAssets);
    for (const id of world.query(RETAINED_LINES_QUERY)) {
        const segments = assets[sprites.handle.get(id) - 1]?.asset.segments;
        if (!segments || !hasDrawableLine(segments)) continue;
        if (!(renderLayers(world, id) & mask) || sprites.opacity.get(id) <= 0) continue;
        const pose = composeRenderGlobalTransform(world, id, new Float32Array(16));
        if (pose.every(Number.isFinite)) visit(id, segments, segments.count, SEGMENT_FLOATS, pose);
    }
}`;
export const sourceLines = { files: {
  [engine + 'extras/lines/index.ts']: source => append('import { composeRenderGlobalTransform } from "../../core/rendering";\n' + source, visitor),
  [engine + 'extras/index.ts']: source => after(source, '    registerGizmo,', '\n    visitLineSources,', 'line exports'),
} };
