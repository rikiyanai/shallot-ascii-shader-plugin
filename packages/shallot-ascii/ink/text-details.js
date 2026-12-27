export const TextPoints = { create: () => ({ source: undefined }) };
// A text progress bar includes its own bracketed track. The example
// that owns both entities supplies their relationship, never a size guess.
export const TextGauge = { create: () => ({ pair: undefined }) };
const clearance = 9, reach = 5;
const shifts = [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5];
const legal = (n) => n >= 0 && n >= 11 * (n % 5);
// Each bit is one possible pen within five pixels. At a gap of 45, even
// the shortest candidate leaves 40 px, where every width is spellable.
function spaces(sign, minimum, edge = false) {
    return Array.from({ length: 51 }, (_, index) => {
        let bits = 0;
        for (let k = 0; k < shifts.length; k++) {
            const gap = index - reach + sign * shifts[k];
            if (gap >= minimum && (edge || legal(gap)))
                bits |= 1 << k;
        }
        return bits;
    });
}
const runs = [0, clearance].map(n => ({ left: spaces(1, n), right: spaces(-1, n), end: spaces(-1, n, true) }));
export function fitGap(left, right, x, size, edge, mote = false) {
    const table = runs[mote ? 1 : 0], end = edge ? table.end : table.right;
    const a = x - left, b = right - x - size;
    if (a < -reach || b < -reach)
        return;
    const bits = table.left[Math.min(45, a) + reach] & end[Math.min(45, b) + reach];
    if (bits)
        return x + shifts[31 - Math.clz32(bits & -bits)];
}
/** A label made for a dark scene is too light for paper and turns to ink. Judge
 * its brightness: as one number, every red is larger than a light grey. */
export function labelInk(color) {
    const light = .2126 * (color >>> 16 & 255) + .7152 * (color >>> 8 & 255) + .0722 * (color & 255);
    return light > 204 ? 0x111111 : color;
}
/** Merge sparse projected points into the true, proportional spaces between
 * strokes. Never move a contour or use impossible whitespace to fit a mote. */
export function placeDetails(words, width, advance) {
    const rows = new Map(), dots = [], labels = new Map();
    for (let i = 0; i < words.length; i += 4) {
        const flag = words[i + 3] >>> 24;
        const d = { x: words[i], row: words[i + 1], glyph: words[i + 2], color: words[i + 3] & 0xffffff };
        if (flag === 255) {
            dots.push(d);
            continue;
        }
        // 254 identifies only the receiver pass. A dot or dash on a
        // contour can have the exact same glyph but is never expendable.
        if (flag === 254)
            d.tone = true;
        else if (flag)
            d.label = true;
        const map = flag && !d.tone ? labels : rows, key = flag && !d.tone ? flag : d.row;
        let list = map.get(key);
        if (!list)
            map.set(key, list = []);
        list.push(d);
    }
    const order = (a, b) => a.x - b.x || a.glyph - b.glyph;
    for (const row of rows.values())
        row.sort(order);
    const insert = (group, label) => {
        const d = group[0], last = group[group.length - 1], size = last.x + advance(last.glyph) - d.x;
        let row = rows.get(d.row);
        if (!row)
            rows.set(d.row, row = []);
        let i = 0, j = 0;
        if (label) {
            while (i < row.length && row[i].x + advance(row[i].glyph) <= d.x - 5)
                i++;
            j = i;
            while (j < row.length && row[j].x < d.x + size + 5)
                j++;
            if (row.slice(i, j).some(g => g.label || g.color !== 0x111111))
                return;
        }
        else {
            while (i < row.length && row[i].x < d.x)
                i++;
            j = i;
            // Keep a clear margin around the projected mote. Remove shading only
            // if the new point and both of its gaps can actually be typeset.
            while (i > 0 && row[i - 1].tone && row[i - 1].x + advance(row[i - 1].glyph) > d.x - clearance)
                i--;
            while (j < row.length && row[j].tone && row[j].x < d.x + size + clearance)
                j++;
        }
        const left = i ? row[i - 1].x + advance(row[i - 1].glyph) : 0, right = row[j]?.x ?? width;
        if (!label && (d.x - left < clearance || right - d.x - size < clearance))
            return;
        let x = fitGap(left, right, d.x, size, j === row.length, !label);
        // In a run of colons the two gaps can briefly have no common legal
        // pen. Only the adjacent tone inside the mote's own travel envelope
        // can yield. Prefer the right so an already settled prefix stays put.
        // Nothing is removed if the replacement itself cannot be spelled.
        if (!label && x === undefined) {
            if (row[j]?.tone && right - d.x - size <= clearance + reach)
                j++;
            else if (row[i - 1]?.tone && d.x - left <= clearance + reach)
                i--;
            else
                return;
            x = fitGap(i ? row[i - 1].x + advance(row[i - 1].glyph) : 0, row[j]?.x ?? width, d.x, size, j === row.length, true);
        }
        // If the backing pattern leaves unspellable gaps, reserve whitespace
        // around the label by consuming only adjacent tone, never another word.
        if (label)
            while (x === undefined) {
                const prev = row[i - 1], next = row[j];
                if (!prev?.tone && !next?.tone)
                    break;
                if (prev?.tone && (!next?.tone || d.x - prev.x <= next.x - d.x - size))
                    i--;
                else
                    j++;
                x = fitGap(i ? row[i - 1].x + advance(row[i - 1].glyph) : 0, row[j]?.x ?? width, d.x, size, j === row.length);
            }
        if (x === undefined)
            return;
        const shift = x - d.x;
        for (const g of group)
            g.x += shift;
        row.splice(i, j - i, ...group);
    };
    for (const [, group] of [...labels].sort(([a], [b]) => a - b))
        insert(group.sort(order), true);
    for (const dot of dots.sort(order))
        insert([dot], false);
    let i = 0;
    for (const row of rows.values())
        for (const g of row) {
            words[i++] = g.x;
            words[i++] = g.row;
            words[i++] = g.glyph;
            words[i++] = g.color;
        }
    return words.subarray(0, i);
}
/** Engine arrowheads store their two wings together. Negative pen pressure
 * starts a new subpath so consecutive, unrelated lines never get connected. */
export function linePaths(state, count, stride, mask) {
    const path = [];
    const point = (i, pressure) => path.push(state.f32[i], state.f32[i + 1], state.f32[i + 2], pressure);
    for (let i = 0; i < count; i++) {
        const at = i * stride;
        if (!(mask & state.layers[i]) || state.f32[at + 3] <= 0)
            continue;
        point(at, -1);
        point(at + 4, 1);
        if (state.u32[at + 11]) {
            point(at, -1);
            point(at + 8, 1);
        }
    }
    return Float32Array.from(path);
}
export const pointShader = (dot) => `
@group(0) @binding(14) var<storage,read> motes:array<vec4f>;
@compute @workgroup_size(64) fn pointMarks(@builtin(global_invocation_id) gid:vec3u){
 // Keep stable particle IDs at low resolution instead of resampling each frame.
 let count=arrayLength(&motes);
 let limit=max(1u,min(arrayLength(&marks)/4u,view.extent.z*view.extent.w/2u));
 let i=gid.x*((count+limit-1u)/limit);
 if(i>=count){return;}
 let clip=view.clip*vec4f(motes[i].xyz,1.);
 if(clip.w<=.3||clip.z<0.||clip.z>clip.w||any(abs(clip.xy)>=vec2f(clip.w))){return;}
 let p=vec2u((clip.xy/clip.w*vec2f(.5,-.5)+.5)*vec2f(view.extent.xy));
 if(depthAt(vec2i(p))>clip.z/clip.w){return;}
 marks[atomicAdd(&command[1],1u)]=Mark(p.x,p.y/17u,${dot}u,0xff111111u);
}
`;
/** Sprite quads span [0,1] in local xy. A screen billboard uses camera
 * right and up, retaining the instance scales, size and normalized pivot. */
export function screenQuad(model, inverse, w, h, ax = 0, ay = 0) {
    const result = model.slice();
    for (const i of [0, 4]) {
        const length = (a) => Math.hypot(a[i], a[i + 1], a[i + 2]);
        const scale = (i ? h : w) * length(model) / (length(inverse) || 1);
        for (let k = 0; k < 3; k++) {
            result[i + k] = inverse[i + k] * scale;
            result[12 + k] = result[12 + k] - result[i + k] * (.5 + (i ? ay : ax));
        }
    }
    return result;
}
