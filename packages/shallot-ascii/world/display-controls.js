export function mountDisplayControls(state, matrix, applyAppearance) {
    const panel = document.createElement('details');
    panel.setAttribute('aria-label', 'Display settings');
    panel.style.cssText = 'position:fixed;top:max(8px,env(safe-area-inset-top));left:max(8px,env(safe-area-inset-left));z-index:10000;background:#fff;color:#111;border:2px solid #111;padding:7px;max-width:calc(100vw - 16px);max-height:55dvh;overflow:auto;box-sizing:border-box';
    // Marking the page as text must not take the panel's words along.
    panel.style.userSelect = panel.style.webkitUserSelect = 'none';
    applyAppearance?.(panel);
    const summary = document.createElement('summary');
    summary.textContent = 'Display';
    summary.style.cssText = 'cursor:pointer;line-height:30px;min-width:44px';
    const controls = document.createElement('div');
    controls.setAttribute('aria-label', 'Display controls');
    controls.style.cssText = 'display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding-top:8px;max-width:420px';
    panel.append(summary, controls);
    const checks = [];
    function checkbox(text, read, write) {
        const label = document.createElement('label'), input = document.createElement('input');
        label.style.cssText = 'display:flex;align-items:center;gap:4px;min-height:44px';
        input.type = 'checkbox';
        input.checked = read();
        input.addEventListener('change', () => write(input.checked));
        label.append(input, ' ' + text);
        controls.append(label);
        checks.push([input, read]);
    }
    checkbox('ASCII', () => state.ascii, value => { state.ascii = value; });
    checkbox('Underdrawing', () => state.underlay, value => { state.underlay = value; });
    checkbox('Text over mesh', () => state.overlay, value => { state.overlay = value; });
    checkbox('Pause drawing', () => state.paused, value => state.pause(value));
    const rows = matrix.control(), input = rows.querySelector('input');
    input.setAttribute('aria-label', 'Rows');
    input.style.cssText = 'width:5em;min-height:44px;font-size:16px;-webkit-user-select:text;user-select:text';
    const auto = document.createElement('button');
    auto.style.minHeight = '44px';
    auto.type = 'button';
    auto.textContent = 'Auto rows';
    auto.addEventListener('click', () => { state.rows = undefined; input.value = ''; });
    const status = document.createElement('output');
    status.setAttribute('aria-live', 'polite');
    status.style.cssText = 'flex-basis:100%;font-size:12px;overflow-wrap:anywhere';
    controls.append(rows, auto, status);
    document.body.append(panel);
    function refresh() {
        for (const [check, read] of checks)
            check.checked = read();
        if (document.activeElement !== input)
            input.value = state.rows?.toString() ?? '';
        input.min = String(matrix.minimumRows);
        const text = state.errors.at(-1) ?? (state.pending ? state.pendingStage ?? 'Preparing geometry' : '');
        if (status.value !== text)
            status.value = text;
    }
    panel.addEventListener('toggle', refresh);
    refresh();
    return { refresh, dispose() { panel.remove(); } };
}
