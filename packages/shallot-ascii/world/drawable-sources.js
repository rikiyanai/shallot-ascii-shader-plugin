// The entities with a mesh, each at the place where the engine draws it this
// frame. Uses only what Shallot publishes about placement.
import { MeshInstance } from '@dylanebert/shallot';
import { composeMat4 } from '@dylanebert/shallot/utils';
import { GlobalTransform } from '@dylanebert/shallot/transform';
import { readRenderGlobalTransform, retainRenderTransformHistory, VisualCorrection } from '@dylanebert/shallot/rendering';
const lanes = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10];
/** Every entity whose placement was written since the engine last cleared its
 * marks, also where the old value is back. Shallot publishes writing a mark but
 * tags World.fieldStorage, which reads them, @internal. Its own sprite and text
 * extras read them this way. The engine version is pinned. */
function visitWritten(world, visit) {
    const { dirty: p } = world.fieldStorage(GlobalTransform, 'translation'), { dirty: q } = world.fieldStorage(GlobalTransform, 'rotation'), { dirty: s } = world.fieldStorage(GlobalTransform, 'scale');
    for (let word = 0; word < Math.max(p.length, q.length, s.length); word++)
        for (let bits = (p[word] ?? 0) | (q[word] ?? 0) | (s[word] ?? 0); bits; bits &= bits - 1)
            visit(word * 32 + 31 - Math.clz32(bits & -bits));
}
/** One World's sources. Their order is the order in which they appeared:
 * where two surfaces lie in one plane, the first one drawn stays. */
export class DrawableSources {
    world;
    members = new Map();
    pose = new Float32Array(12);
    stops;
    constructor(world) {
        this.world = world;
        // Gone with either component, also when it is back before the next frame:
        // the engine ended the lease, and the number may be another entity's.
        const left = (eid, present) => { if (!present)
            this.drop(eid); };
        this.stops = [MeshInstance, GlobalTransform].map(component => world.observeMembership(component, left));
    }
    /** Once a frame, before the engine clears its marks. Several ticks can move an
     * entity and put it back: the engine still blends that move, so read it again. */
    beginFrame() {
        const { members } = this, tick = this.world.time.fixedTick;
        visitWritten(this.world, eid => { const member = members.get(eid); if (member) {
            member.since = tick;
            member.resting = false;
        } });
    }
    drop(eid) { this.members.get(eid)?.release(); this.members.delete(eid); }
    dispose() { for (const stop of this.stops)
        stop(); for (const eid of [...this.members.keys()])
        this.drop(eid); }
    read() {
        const { world, members, pose } = this, handles = world.storage(MeshInstance).mesh, tick = world.time.fixedTick;
        const { translation: { column: p }, rotation: { column: q }, scale: { column: s } } = world.storage(GlobalTransform);
        for (const eid of world.query([MeshInstance, GlobalTransform])) {
            let member = members.get(eid);
            if (!member) {
                // Asked for now, the engine has both ends of the first move to blend.
                member = { eid, mesh: 0, worldFromSource: new Float32Array(16), written: new Float32Array(12).fill(NaN), drawn: new Float32Array(12).fill(NaN),
                    since: tick, resting: false, release: retainRenderTransformHistory(world, eid) };
                members.set(eid, member);
            }
            member.mesh = handles.get(eid);
            const j = eid * 4, { written, drawn } = member;
            if (written[0] !== p[j] || written[1] !== p[j + 1] || written[2] !== p[j + 2] ||
                written[4] !== q[j] || written[5] !== q[j + 1] || written[6] !== q[j + 2] || written[7] !== q[j + 3] ||
                written[8] !== s[j] || written[9] !== s[j + 1] || written[10] !== s[j + 2]) {
                written.set([p[j], p[j + 1], p[j + 2], 0, q[j], q[j + 1], q[j + 2], q[j + 3], s[j], s[j + 1], s[j + 2]]);
                member.since = tick;
                member.resting = false;
            }
            if (member.resting && !world.has(eid, VisualCorrection))
                continue;
            readRenderGlobalTransform(world, eid, pose);
            member.resting = member.since !== tick && !world.has(eid, VisualCorrection);
            if (lanes.every(k => drawn[k] === pose[k]))
                continue;
            drawn.set(pose);
            composeMat4(pose[0], pose[1], pose[2], pose[4], pose[5], pose[6], pose[7], pose[8], pose[9], pose[10], member.worldFromSource);
        }
        return members.values();
    }
}
