// Writes one page into the document, with its colours.
import { isDefaultTextInk, OCCLUDED_FLAG, ROW_PITCH } from '../../contracts/text-frame.js';
const DEFAULT_INK = '#181614';
function unpackRgbaToCss(packed, order) {
    const r = (packed >>> (order === 'rgb' ? 16 : 0)) & 255;
    const g = (packed >>> 8) & 255;
    const b = (packed >>> (order === 'rgb' ? 0 : 16)) & 255;
    const a = (packed >>> 24) & 255;
    if (isDefaultTextInk(packed))
        return DEFAULT_INK;
    if (a >= 250)
        return `rgb(${r},${g},${b})`;
    return `rgba(${r},${g},${b},${(a / 255).toFixed(2)})`;
}
function buildColoredDomFragment(frame) {
    const rows = frame.nativeRows;
    const chars = frame.chars ?? [];
    const byRow = new Map();
    for (const ch of chars) {
        if ((ch[4] & OCCLUDED_FLAG) !== 0)
            continue;
        const row = Math.round(ch[2] / ROW_PITCH);
        let list = byRow.get(row);
        if (!list) {
            list = [];
            byRow.set(row, list);
        }
        list.push({ x: ch[1], cp: ch[0], fg: unpackRgbaToCss(ch[5], frame.inkOrder) });
    }
    for (const list of byRow.values()) {
        list.sort((a, b) => a.x - b.x);
    }
    const frag = document.createDocumentFragment();
    let nodes = 0;
    for (let r = 0; r < rows.length; r++) {
        const line = rows[r] ?? '';
        const rowChars = byRow.get(r);
        if (!rowChars || rowChars.length === 0) {
            frag.appendChild(document.createTextNode(r + 1 < rows.length ? `${line}\n` : line));
            nodes++;
            continue;
        }
        let ci = 0;
        let curColor = DEFAULT_INK;
        let buf = '';
        const flush = () => {
            if (!buf)
                return;
            if (curColor === DEFAULT_INK) {
                frag.appendChild(document.createTextNode(buf));
            }
            else {
                const span = document.createElement('span');
                span.style.color = curColor;
                span.textContent = buf;
                frag.appendChild(span);
            }
            nodes++;
            buf = '';
        };
        for (const ch of line) {
            const cp = ch.codePointAt(0) ?? 32;
            if (cp === 0x20 || cp === 0x3000) {
                buf += ch;
                continue;
            }
            let fg = DEFAULT_INK;
            while (ci < rowChars.length && rowChars[ci].cp !== cp) {
                ci++;
            }
            if (ci < rowChars.length) {
                fg = rowChars[ci].fg;
                ci++;
            }
            if (fg !== curColor) {
                flush();
                curColor = fg;
            }
            buf += ch;
        }
        if (r + 1 < rows.length)
            buf += '\n';
        flush();
    }
    return { frag, nodes };
}
const spanInk = new WeakMap();
// Reconcile only the runs. A change to a highlight does not split the rest
// of the page by code point or discard neighbouring text nodes.
function writeRuns(node, text, runs, ink) {
    let cursor = 0, count = 0;
    const put = (end, rgb) => {
        if (cursor === end)
            return;
        const value = text.slice(cursor, end);
        const old = node.childNodes[count++];
        let child;
        if (rgb === undefined) {
            child = old instanceof Text ? old : document.createTextNode(value);
            if (child.data !== value)
                child.data = value;
        }
        else {
            child = old instanceof HTMLSpanElement ? old : document.createElement('span');
            if (spanInk.get(child) !== rgb) {
                child.style.color = ink(rgb);
                spanInk.set(child, rgb);
            }
            if (child.textContent !== value)
                child.textContent = value;
        }
        if (!old)
            node.appendChild(child);
        else if (child !== old)
            node.replaceChild(child, old);
        cursor = end;
    };
    for (const [start, end, rgb] of runs) {
        if (start < cursor || end <= start || end > text.length)
            continue;
        put(start);
        put(end, rgb);
    }
    put(text.length);
    while (node.childNodes.length > count)
        node.lastChild.remove();
    return count;
}
// Default-colour exports and the compact stream both use one text node.
const plainInk = (frame) => !frame.chars ||
    frame.chars.every(ch => (ch[4] & OCCLUDED_FLAG) !== 0 || unpackRgbaToCss(ch[5], frame.inkOrder) === DEFAULT_INK);
function writePage(node, frame, ink) {
    const rows = frame.nativeRows;
    if (frame.inkRuns?.length)
        return writeRuns(node, rows.join('\n'), frame.inkRuns, ink);
    if (plainInk(frame)) {
        const text = rows.join('\n');
        const child = node.firstChild;
        if (child instanceof Text && !child.nextSibling) {
            if (child.data !== text)
                child.data = text;
        }
        else
            node.textContent = text;
        return 1;
    }
    const { frag, nodes } = buildColoredDomFragment(frame);
    node.replaceChildren(frag);
    return nodes;
}
const sheets = new WeakMap();
const sameRuns = (inks, runs) => inks.length === runs.length * 3 && runs.every((run, i) => run[0] === inks[i * 3] && run[1] === inks[i * 3 + 1] && run[2] === inks[i * 3 + 2]);
// Two sheets take turns inside the page. Editing the text of the layer on the
// screen made Chrome hold back every frame for 0.3 to 1 s, at the same views
// of a busy scene each time. A sheet that was off the screen does not. Only
// one is attached, so the page still reads, selects and copies as one text.
// The other keeps its nodes for the next page.
/** Shows `frame` in `page` and returns the number of its nodes. */
export function turnPage(page, frame, ink) {
    let pair = sheets.get(page);
    if (!pair)
        sheets.set(page, pair = { inks: [] });
    const text = frame.nativeRows.join('\n'), runs = frame.inkRuns ?? [], plain = runs.length > 0 || plainInk(frame);
    // Never turn it merely because the GPU published the same page again.
    if (plain && pair.shown && page.firstChild === pair.shown && pair.text === text && sameRuns(pair.inks, runs))
        return pair.shown.childNodes.length;
    let next = pair.resting;
    if (!next) {
        next = document.createElement('div');
        next.style.cssText = 'position:absolute;inset:0;background:inherit;will-change:transform';
    }
    const nodes = writePage(next, frame, ink);
    page.replaceChildren(next);
    pair.resting = pair.shown;
    pair.shown = next;
    pair.text = plain ? text : undefined;
    pair.inks.length = 0;
    for (const [start, end, rgb] of runs)
        pair.inks.push(start, end, rgb);
    return nodes;
}
