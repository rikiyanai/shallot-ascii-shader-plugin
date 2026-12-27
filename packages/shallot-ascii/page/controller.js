export function pageState(canvas) {
    return { canvas, rows: undefined, textVisible: false, ascii: true, underlay: false, overlay: false, paused: false, pending: true, pendingStage: 'Drawing geometry',
        errors: [], residentFrames: new Map(), displayText: async () => [], suspendText() { }, onState() { }, pause(paused) { this.paused = paused; }, exportText: async () => [],
        fail(error) { const text = error instanceof Error ? error.message : String(error); if (!this.errors.includes(text))
            this.errors.push(text); this.onState(); } };
}
