// Layout is independent of the stream of glyphs. Keep camera extents, never
// the text itself. Resize even a stationary or selected page without another
// GPU readback. Offsets are relative to the same host as the canvas.
export function sheetLayout(canvas, signal) {
    const boxes = new Map();
    let left = 0, top = 0, width = 0, height = 0;
    function fit(node, page) {
        const view = page.viewport;
        const scale = Math.min(width * (view?.width ?? 1) / Math.max(1, page.width), height * (view?.height ?? 1) / Math.max(1, page.height));
        node.style.left = (left + (view?.x ?? 0) * width) + 'px';
        node.style.top = (top + (view?.y ?? 0) * height) + 'px';
        node.style.width = page.width + 'px';
        node.style.height = page.height + 'px';
        node.style.transform = 'scale(' + scale + ')';
    }
    function refresh() {
        if (signal.aborted)
            return;
        ({ width, height } = canvas.getBoundingClientRect());
        left = canvas.offsetLeft;
        top = canvas.offsetTop;
        boxes.forEach((page, node) => fit(node, page));
    }
    const resize = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(refresh) : undefined;
    if (resize) {
        resize.observe(canvas);
        if (canvas.parentElement)
            resize.observe(canvas.parentElement);
    }
    window.addEventListener('resize', refresh, { signal });
    signal.addEventListener('abort', () => { resize?.disconnect(); boxes.clear(); });
    return {
        remove(node) { boxes.delete(node); },
        place(node, w, h, view) {
            if (!width || !resize)
                refresh();
            const old = boxes.get(node);
            const box = old?.viewport;
            if (old && old.width === w && old.height === h &&
                box?.x === view?.x && box?.y === view?.y && box?.width === view?.width && box?.height === view?.height)
                return;
            const page = { width: w, height: h, viewport: view && { ...view } };
            boxes.set(node, page);
            fit(node, page);
        },
    };
}
