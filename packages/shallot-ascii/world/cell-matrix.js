import { Camera, CameraViewport, Resolution, Views } from '@dylanebert/shallot/rendering';
const matrices = new WeakMap();
export class CellMatrix {
    minimumRows = 1;
    maxRows = 240;
    rows;
    constructor() { const n = typeof location === 'undefined' ? 0 : Number(new URL(location.href).searchParams.get('rows')); this.rows = n > 0 ? Math.min(this.maxRows, Math.round(n)) : undefined; }
    /** The rows a game starts with. The page address goes first. */
    start(rows) { if (typeof location === 'undefined' || !new URL(location.href).searchParams.has('rows'))
        this.rows ??= rows; }
    bind(control) {
        Object.defineProperty(control, 'rows', { configurable: true, get: () => this.rows, set: (value) => { this.rows = value; } });
    }
    setMinimumRows(n) { this.minimumRows = n; if (this.rows && this.rows < n)
        this.rows = undefined; }
    /** Cameras whose Resolution is set here, with the one they had before. */
    pinned = new Map();
    /** Give every camera the pixels that the wanted rows need on its own canvas.
     * Must run before the engine sizes the views, in PrepareViewsSystem. */
    apply(world) {
        const views = world.resource(Views);
        for (const [eid, { camera }] of this.pinned)
            if (!world.resolve(camera) || !world.has(eid, Camera))
                this.pinned.delete(eid);
        const cameras = [...world.query([Camera])];
        for (const eid of cameras) {
            const view = views.get(eid), inset = cameras.length > 1 && world.has(eid, CameraViewport) ? world.storage(CameraViewport).height.get(eid) : 0;
            if (!this.rows && !(inset > 0)) {
                this.unpin(world, eid);
                continue;
            }
            // A camera without a view gets the page's first canvas from the engine in this frame.
            const canvas = view ? view.canvas : typeof document === 'undefined' ? null : document.querySelector('canvas');
            if (!canvas) {
                this.unpin(world, eid);
                continue;
            }
            const { clientWidth, clientHeight } = canvas;
            if (!clientWidth || !clientHeight)
                continue;
            // The engine crops Resolution by the viewport fraction. Keep enough
            // native rows for small map features without enlarging the main page.
            const minHeight = inset > 0 ? Math.min(4096, Math.ceil(24 * 17 * clientHeight / inset)) : 0;
            const height = Math.max(minHeight, (this.rows ?? 0) * 17), width = Math.round(height * clientWidth / clientHeight), fields = world.storage(Resolution);
            if (!this.pinned.has(eid)) {
                const own = world.has(eid, Resolution);
                this.pinned.set(eid, { camera: world.ref(eid), own, width: own ? fields.width.get(eid) : 0, height: own ? fields.height.get(eid) : 0 });
                if (!own)
                    world.add(eid, Resolution);
            }
            fields.width.set(eid, width);
            fields.height.set(eid, height);
        }
    }
    unpin(world, eid) {
        const before = this.pinned.get(eid);
        if (!before)
            return;
        this.pinned.delete(eid);
        if (!world.resolve(before.camera) || !world.has(eid, Resolution))
            return;
        if (!before.own)
            return world.remove(eid, Resolution);
        const fields = world.storage(Resolution);
        fields.width.set(eid, before.width);
        fields.height.set(eid, before.height);
    }
    /** Give every camera back the Resolution it had. */
    release(world) { for (const eid of [...this.pinned.keys()])
        this.unpin(world, eid); }
    control() {
        const label = document.createElement('label');
        label.append(' Rows ');
        const input = document.createElement('input');
        input.type = 'number';
        input.placeholder = 'Auto';
        input.min = String(this.minimumRows);
        input.max = String(this.maxRows);
        input.value = this.rows?.toString() ?? '';
        input.onchange = () => { this.rows = input.value ? Math.min(this.maxRows, Math.max(this.minimumRows, Math.round(+input.value))) : undefined; };
        label.append(input);
        return label;
    }
}
export function cellMatrix(world) { let matrix = matrices.get(world); if (!matrix) {
    matrix = new CellMatrix();
    matrices.set(world, matrix);
} return matrix; }
