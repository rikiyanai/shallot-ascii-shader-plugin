// The words, gauges and locators of a scene, written on the page as text.
import { Billboard } from '@dylanebert/shallot/rendering';
import { GlobalTransform, Sprite, SpriteFill, Text } from '@dylanebert/shallot';
import { Content } from '@dylanebert/shallot/extras';
import { qRotate } from '@dylanebert/shallot/utils';
import { labelInk, TextGauge } from '../ink/text-details.js';
import { CameraLocators, locatorLabel } from '../page/text-viewports.js';
/** `text` is off while the page shows shaded surfaces, where a gauge keeps its form. */
export function sceneLabels(world, camera, view, clip, shown, { ascii, text }) {
    const { translation } = world.storage(GlobalTransform), labels = [], written = new Set();
    const marker = view.inset && ascii ? world.resource(CameraLocators).get(camera) : undefined;
    if (marker !== undefined && world.has(marker, GlobalTransform) && shown(marker)) {
        const label = locatorLabel(camera, marker, clip, translation.x.get(marker), translation.y.get(marker), translation.z.get(marker), view.width, view.height);
        if (label) {
            labels.push(label);
            written.add(marker);
        }
    }
    const lane = (i, x, y, z, w = 1) => clip[i] * x + clip[i + 4] * y + clip[i + 8] * z + clip[i + 12] * w;
    const write = (id, name, value, color, x, y, z) => {
        if (!value || !shown(id))
            return false;
        const w = lane(3, x, y, z), depth = lane(2, x, y, z) / w;
        if (w <= 0 || depth < 0 || depth > 1)
            return false;
        const left = (1 + lane(0, x, y, z) / w) * view.width / 2, top = (1 - lane(1, x, y, z) / w) * view.height / 2;
        if (left < 0 || left >= view.width || top < 0 || top >= view.height)
            return false;
        labels.push({ id: name, reference: id, text: value, anchor: [left, top], depth, pivot: [.5, 1], justify: 0,
            maxEmWidth: 1, depthBias: 0, opacity: 1, color, camera: String(camera) });
        return true;
    };
    const annotate = (id, value, color) => write(id, String(id), value, color, translation.x.get(id), translation.y.get(id), translation.z.get(id));
    /** A sign of several lines, on a floor or a wall. Its lines stand under each
     * other, a whole number of the page's 17 px rows apart. Each has the depth of
     * the sign's plane at its row, so what stands in front covers it. A plane seen
     * edge-on has no such place, or one far from the sign: then no line is written. */
    const sign = (id, lines, color, size) => {
        const { rotation: q, scale: s } = world.storage(GlobalTransform), turn = (a, b) => qRotate(q.x.get(id), q.y.get(id), q.z.get(id), q.w.get(id), a, b, 0);
        const x = translation.x.get(id), y = translation.y.get(id), z = translation.z.get(id), w = lane(3, x, y, z);
        if (w <= 0)
            return;
        // One line down the sign, and one unit across it.
        const [dx, dy, dz] = turn(0, -1.2 * size * s.y.get(id)), [ax, ay, az] = turn(1, 0);
        const move = (i, at) => [lane(i, dx, dy, dz, 0) - at * lane(3, dx, dy, dz, 0), lane(i, ax, ay, az, 0) - at * lane(3, ax, ay, az, 0)];
        const u = lane(0, x, y, z) / w, v = lane(1, x, y, z) / w, [downX, acrossX] = move(0, u);
        const step = Math.hypot(downX * view.width, move(1, v)[0] * view.height) / 2 / w;
        const gap = Math.max(1, Math.round(step / 17)) * 34 / view.height, places = [];
        for (let i = 0; i < lines.length; i++) {
            const at = v - (i - (lines.length - 1) / 2) * gap, [downY, acrossY] = move(1, at);
            const k = (at - v) * w / (acrossX * downY - downX * acrossY), t = k * acrossX, r = -k * downX;
            const place = [x + t * dx + r * ax, y + t * dy + r * ay, z + t * dz + r * az], far = lane(3, ...place) / w;
            if (!(far > .5 && far < 2))
                return;
            places.push(place);
        }
        lines.forEach((line, i) => write(id, id + ':' + i, line, color, ...places[i]));
    };
    const texts = world.storage(Text), content = world.resource(Content);
    for (const id of world.query([Text, GlobalTransform])) {
        if (texts.opacity.get(id) <= 0 || texts.depthBias.get(id) <= -.5)
            continue;
        const value = content.name(texts.content.get(id));
        // Font-atlas weapon animations already have their own selectable layer.
        if (!value)
            continue;
        if (value.includes('\n')) {
            const lines = value.split('\n');
            if (texts.billboard.get(id) === Billboard.World && lines.every(line => line.length <= 80))
                sign(id, lines, labelInk(texts.color.get(id)), texts.fontSize.get(id));
            continue;
        }
        if (value.length > 80)
            continue;
        annotate(id, value, labelInk(texts.color.get(id)));
    }
    const gauge = text ? world.resource(TextGauge).pair?.() : undefined, sprites = world.storage(Sprite);
    for (const id of world.query([Sprite, GlobalTransform])) {
        if (sprites.opacity.get(id) <= 0 || sprites.fillMethod.get(id) !== SpriteFill.Horizontal)
            continue;
        const n = Math.round(8 * Math.min(1, Math.max(0, sprites.fillAmount.get(id))));
        const drawn = annotate(id, '[' + '='.repeat(n) + ' '.repeat(8 - n) + ']', 0x111111);
        if (text)
            written.add(id);
        if (drawn && gauge?.bar === id)
            written.add(gauge.backing);
    }
    return { labels, written };
}
