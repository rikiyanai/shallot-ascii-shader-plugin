/** Entities drawn by their own material program, grouped into instanced
 * calls. A shader reaches an entity's data through its row in `rows`, read at
 * the instance index, so a call never binds anything per entity. Groups and
 * opaque rows stay from frame to frame. They change only when an entity joins,
 * leaves, or takes another program, mesh, image set or table row; moving an
 * entity changes none of these. */
export interface ReceiverTraits {
    readonly type: number;
    readonly mesh: number;
    readonly alpha: number;
    readonly cull: number;
    /** The caller's own split between otherwise equal entities. */
    readonly kind: number;
}
export interface ReceiverMember {
    readonly eid: number;
}
export interface ReceiverGroup extends ReceiverTraits {
    readonly transparent: boolean;
    readonly images: readonly number[];
    readonly members: readonly ReceiverMember[];
}
/** One instanced call: `count` rows from `first`, all of one group. */
export interface ReceiverRun<G> {
    readonly group: G;
    readonly first: number;
    readonly count: number;
}
type Member<G> = { eid: number; group: G; transform: number; instance: number; seen: number; distance: number };
const stride = 4;
function sameList(a: readonly number[], b: readonly number[]): boolean {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
}

export class ReceiverBatches<G extends ReceiverGroup> {
    /** Per instance: entity, transform row, mesh-instance row + 1, 0. */
    rows = new Uint32Array(0);
    private readonly members = new Map<number, Member<G>>();
    private readonly groups = new Map<string, G>();
    private readonly blended: Member<G>[] = [];
    private order: Member<G>[] = [];
    private solid = 0;
    private frame = 0;
    private changed = false;

    private readonly make: (traits: ReceiverTraits, images: readonly number[]) => G;

    /** `make` turns shared traits into the caller's group record. */
    constructor(make: (traits: ReceiverTraits, images: readonly number[]) => G) {
        this.make = make;
    }

    begin(): void {
        this.frame++;
        this.order.length = 0;
    }

    /** Name one entity of this frame. `images` may be reused by the caller. */
    add(eid: number, traits: ReceiverTraits, images: readonly number[], transform: number, instance: number): void {
        let member = this.members.get(eid);
        const group = member?.group;
        if (!group || group.type !== traits.type || group.mesh !== traits.mesh || group.alpha !== traits.alpha ||
            group.cull !== traits.cull || group.kind !== traits.kind || !sameList(images, group.images)) {
            const key = `${traits.type}:${traits.mesh}:${traits.alpha}:${traits.cull}:${traits.kind}:${images}`;
            let next = this.groups.get(key);
            if (!next) this.groups.set(key, (next = this.make({ ...traits }, [...images])));
            if (member) member.group = next;
            else this.members.set(eid, (member = { eid, group: next, transform, instance, seen: 0, distance: 0 }));
            this.changed = true;
        }
        if (member!.transform !== transform || member!.instance !== instance) {
            member!.transform = transform;
            member!.instance = instance;
            this.changed = true;
        }
        member!.seen = this.frame;
        this.order.push(member!);
    }

    /** Settle this frame's rows. Returns the first and last + 1 row to upload.
     * Opaque groups lie one after the other; blended entities follow, from the
     * farthest to the nearest. */
    settle(distance: (eid: number) => number): readonly [number, number] {
        const count = this.order.length;
        let first = count, last = 0;
        if (this.changed || this.members.size !== count) {
            this.changed = false;
            for (const member of this.members.values()) if (member.seen !== this.frame) this.members.delete(member.eid);
            for (const group of this.groups.values()) (group.members as ReceiverMember[]).length = 0;
            this.blended.length = 0;
            for (const member of this.order) {
                (member.group.members as ReceiverMember[]).push(member);
                if (member.group.transparent) this.blended.push(member);
            }
            this.solid = 0;
            if (this.rows.length < count * stride) this.rows = new Uint32Array(Math.max(16, Math.ceil(count * 1.5)) * stride);
            for (const [key, group] of this.groups) {
                if (!group.members.length) this.groups.delete(key);
                else if (!group.transparent) for (const member of group.members) this.write(this.solid++, member as Member<G>);
            }
            first = 0;
            last = this.solid;
        }
        for (const member of this.blended) member.distance = distance(member.eid);
        this.blended.sort((a, b) => b.distance - a.distance || a.eid - b.eid);
        this.blended.forEach((member, i) => {
            const row = this.solid + i;
            if (!this.write(row, member)) return;
            first = Math.min(first, row);
            last = row + 1;
        });
        return [first, last];
    }

    list(): IterableIterator<G> {
        return this.groups.values();
    }

    /** The calls for the groups that can draw now. Only direct neighbours in
     * the blended order share one. */
    runs(ready: (group: G) => boolean): ReceiverRun<G>[] {
        const out: ReceiverRun<G>[] = [], open = new Set<G>();
        let first = 0;
        for (const group of this.groups.values()) {
            const drawn = ready(group);
            if (drawn) open.add(group);
            if (group.transparent) continue;
            if (drawn) out.push({ group, first, count: group.members.length });
            first += group.members.length;
        }
        for (let i = 0; i < this.blended.length; ) {
            const start = i, group = this.blended[i]!.group;
            while (i < this.blended.length && this.blended[i]!.group === group) i++;
            if (open.has(group)) out.push({ group, first: this.solid + start, count: i - start });
        }
        return out;
    }

    private write(row: number, member: Member<G>): boolean {
        const at = row * stride, rows = this.rows;
        if (rows[at] === member.eid && rows[at + 1] === member.transform && rows[at + 2] === member.instance + 1) return false;
        rows[at] = member.eid;
        rows[at + 1] = member.transform;
        rows[at + 2] = member.instance + 1;
        return true;
    }
}
