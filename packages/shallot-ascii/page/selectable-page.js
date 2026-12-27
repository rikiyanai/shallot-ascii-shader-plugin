import { sheetLayout } from './sheet-layout.js';
import { explainTextFont } from './text-font.js';
import { turnPage } from './text-sheets.js';
const FAMILY = 'ShallotSaitamaar', PAGE = 'shallot-text-page', INSET = 'shallot-text-viewport';
const STYLE = `
@font-face {
  font-family: '${FAMILY}';
  src: url('${new URL('../../../assets/font/Saitamaar.ttf', import.meta.url).href}') format('truetype');
  font-weight: 400;
  font-style: normal;
  font-display: block;
}
.${PAGE}, .${PAGE} *, .${INSET}, .${INSET} * {
  -webkit-user-select: text !important;
  user-select: text !important;
  -webkit-touch-callout: default !important;
}
.${PAGE}::selection, .${PAGE} *::selection {
  background: rgba(255, 136, 28, 0.35);
}
`;
const PRE = [
    'position:absolute',
    'left:0',
    'top:0',
    'margin:0',
    'padding:0',
    'background:#ffffff',
    'color:#181614',
    `font:400 16px/17px '${FAMILY}','MS PGothic',monospace`,
    '-webkit-text-size-adjust:none',
    'letter-spacing:0',
    'font-kerning:none',
    'font-variant-ligatures:none',
    'white-space:pre',
    'overflow:hidden',
    'transform-origin:0 0',
    // The engine mounts interactive UI at z-index 1 in the same host.
    'z-index:0',
    'pointer-events:none',
    'cursor:crosshair',
    'display:none',
    'contain:layout style paint',
].join(';');
const plainInk = (rgb) => '#' + rgb.toString(16).padStart(6, '0');
/** Shows the pages of one renderer over that renderer's own canvas. It gives
 * the canvas back whenever the text is off, and holds still while text is selected. */
export class SelectablePage {
    enabled = true;
    selecting = false;
    element;
    insets = [];
    status = { frame: -1, pages: 0, nodes: 0, held: false };
    listeners = new Set();
    ink = plainInk;
    style;
    main;
    layout;
    attached;
    /** The canvas that the text lies on now. */
    canvas;
    /** That canvas's own opacity, while the text covers it. */
    opacity;
    reading = false;
    get visible() { return this.element?.style.display === 'block'; }
    open(options) {
        if (this.element)
            throw Error('This World already has a text page. Add selectableText() once.');
        this.enabled = options.enabled;
        if (options.ink)
            this.ink = options.ink;
        this.style = document.createElement('style');
        this.style.textContent = STYLE;
        document.head.appendChild(this.style);
        // The browser asks for a font only when text first needs it. Start now,
        // while the scene loads, or the first picture stays invisible.
        explainTextFont(document, `16px '${FAMILY}'`, options.signal);
        this.element = document.createElement('pre');
        this.element.className = PAGE;
        this.element.setAttribute('aria-label', 'Live proportional Unicode text frame');
        this.element.style.cssText = PRE;
    }
    close() {
        this.detach();
        this.listeners.clear();
        this.element = undefined;
        this.style?.remove();
    }
    enable(on) {
        this.enabled = on;
        if (!on)
            this.select(false);
        this.status.frame = -1;
    }
    onSelect(changed) {
        this.listeners.add(changed);
        changed(this.selecting);
        return () => { this.listeners.delete(changed); };
    }
    select(on) {
        if (on === this.selecting || on && !(this.enabled && this.visible))
            return;
        this.selecting = this.status.held = on;
        // A document has one pointer. While it is locked nobody can select.
        if (on && document.pointerLockElement)
            document.exitPointerLock();
        // The simulation may be paused, so do not wait for a frame.
        for (const page of this.pages())
            page.style.pointerEvents = on ? 'auto' : 'none';
        if (this.element)
            this.element.style.cursor = on ? 'text' : 'crosshair';
        if (!on && this.chosen())
            window.getSelection().removeAllRanges();
        for (const changed of this.listeners)
            changed(on);
    }
    /** Once per browser frame: shows the newest page of `main`, the World's renderer now. */
    present(main) {
        if (main !== this.main || main?.canvas !== this.canvas)
            this.attach(main);
        const { element, canvas, layout } = this;
        if (!main || !element || !canvas || !layout)
            return;
        if (!this.wanted(main)) {
            main.suspendText();
            this.reveal();
            return;
        }
        // A selection left in hidden text must not keep that text hidden.
        this.status.held = this.selecting || this.visible && this.chosen() && !window.getSelection().isCollapsed;
        if (this.status.held)
            main.suspendText();
        if (this.status.held || this.reading)
            return;
        // The page on the screen, not the simulation, decides when to read again.
        const displayed = main.residentFrames.values().next().value;
        if (displayed && displayed.frame === this.status.frame && this.visible)
            return;
        this.reading = true;
        const current = () => this.layout === layout;
        void main.displayText().then((pages) => {
            if (!current())
                return;
            const page = pages[0];
            if (!this.wanted(main))
                return this.reveal();
            if (this.status.held)
                return;
            // Right after the canvas, so what a game puts above its canvas stays above the text.
            if (element.parentNode !== canvas.parentNode)
                canvas.after(...this.pages());
            if (!page?.nativeRows.some((row) => /\S/.test(row)) || !element.isConnected)
                return this.reveal();
            const [width, height] = page.page?.extent_px ?? [canvas.width, canvas.height];
            layout.place(element, width, height);
            if (page.frame !== this.status.frame || !this.visible) {
                this.status.nodes = turnPage(element, page, this.ink);
                this.status.frame = page.frame;
                this.status.pages++;
            }
            this.showInsets(layout, pages.slice(1));
            element.style.display = 'block';
            if (canvas.style.opacity !== '0') {
                this.opacity = canvas.style.opacity;
                canvas.style.opacity = '0';
            }
            main.textVisible = true;
        }, () => {
            // The page went away while it was read, as at a resize. The next one is asked for again.
            if (current() && !(this.wanted(main) && this.status.held))
                this.reveal();
        }).catch((error) => {
            if (!current())
                return;
            this.reveal();
            main.fail('MAIN cannot show the page as text: ' + (error instanceof Error ? error.message : String(error)));
        }).finally(() => { this.reading = false; });
    }
    pages() { return this.element ? [this.element, ...this.insets] : []; }
    /** Whether the person's selection lies in this World's text. */
    chosen() {
        const selection = window.getSelection();
        return !!selection && this.pages().some((page) => page.contains(selection.anchorNode) || page.contains(selection.focusNode));
    }
    wanted(main) {
        return this.enabled && main.ascii && !main.underlay && !main.overlay;
    }
    /** A World can move its picture to another canvas. The text goes with it. */
    attach(main) {
        this.detach();
        this.main = main;
        const canvas = this.canvas = main?.canvas;
        if (!canvas || !this.element)
            return;
        this.attached = new AbortController();
        this.layout = sheetLayout(canvas, this.attached.signal);
    }
    detach() {
        this.reveal();
        // The old renderer may go on without this page. It need not keep pages for it.
        this.main?.suspendText();
        this.attached?.abort();
        this.layout = undefined;
        this.main = undefined;
        this.canvas = undefined;
        this.status.frame = -1;
        for (const page of this.pages())
            page.remove();
        this.insets.length = 0;
    }
    /** Gives the picture back to the canvas. */
    reveal() {
        this.select(false);
        this.status.held = false;
        for (const page of this.pages())
            page.style.display = 'none';
        if (this.main)
            this.main.textVisible = false;
        if (this.opacity !== undefined)
            this.canvas.style.opacity = this.opacity;
        this.opacity = undefined;
    }
    /** Each camera with a viewport has its own native page, placed on the canvas and not in the main camera's rows. */
    showInsets(layout, pages) {
        let count = 0;
        for (const page of pages) {
            const extent = page.page?.extent_px;
            if (!page.viewport || !extent || !page.nativeRows.length)
                continue;
            let node = this.insets[count++];
            if (!node) {
                node = document.createElement('pre');
                node.className = INSET;
                node.setAttribute('aria-label', 'Live camera inset');
                node.style.cssText = PRE;
                node.style.outline = '2px solid currentColor';
                this.pages().at(-1).after(node);
                this.insets.push(node);
            }
            layout.place(node, extent[0], extent[1], page.viewport);
            turnPage(node, page, this.ink);
            node.style.display = 'block';
        }
        for (const node of this.insets.splice(count)) {
            layout.remove(node);
            node.remove();
        }
    }
}
