/**
 * The first-paint bootstrap surface. This is deliberately smaller than the
 * real Shallot loader: it exists before any module can run, reports only wall
 * elapsed time, and yields exactly once to the existing loader/frame notice.
 *
 * The browser copy is emitted inline by injectBootstrapHtml(), so a failed
 * module fetch can leave a useful error instead of a blank canvas. Keep the
 * controller self-contained; BOOTSTRAP_RUNTIME is generated from it below.
 */
export declare const BOOTSTRAP_ID = "shallot-bootstrap";
export declare const BOOTSTRAP_STYLE_ID = "shallot-bootstrap-style";
export declare const BOOTSTRAP_CSS = "#shallot-bootstrap{position:fixed;inset:0;z-index:10001;display:flex;align-items:center;justify-content:center;box-sizing:border-box;padding:16px;background:#fff;color:#111;font:16px/1.4 'Xanh Mono',Consolas,monaco,monospace;letter-spacing:0;pointer-events:none}\n#shallot-bootstrap [data-shallot-bootstrap-status]{margin:0;max-width:min(70ch,calc(100vw - 32px));white-space:pre-wrap;text-align:center}\n#shallot-bootstrap [data-shallot-bootstrap-error]{margin:12px 0 0;max-width:min(90ch,calc(100vw - 32px));max-height:45vh;overflow:auto;white-space:pre-wrap;text-align:left;border:2px solid #000;padding:10px;pointer-events:auto}\n#shallot-bootstrap[data-state=\"error\"]{pointer-events:auto}";
export declare const BOOTSTRAP_MARKUP = "<section id=\"shallot-bootstrap\" data-shallot-bootstrap data-state=\"loading\" role=\"status\" aria-live=\"polite\" aria-busy=\"true\"><p data-shallot-bootstrap-status>Loading MAIN\u2026 elapsed 0.0s</p><pre data-shallot-bootstrap-error role=\"alert\" hidden></pre></section>";
/**
 * Attach the first-paint controller to an already-emitted bootstrap element.
 * The optional environment is used only by focused DOM tests; the generated
 * browser call uses the real global window, timers and clock.
 */
export declare function startBootstrap(root: any, environment?: {}): {
    startedAt: any;
    handoff(owner: any): boolean;
    fail(reason: any): void;
} | null;
/** Inline browser source for pages that have not loaded any module yet. */
export declare const BOOTSTRAP_RUNTIME: string;
/**
 * For a page that brings its own first card. Its own guard turns any error into
 * a dead page, drops the reason, and keeps listening after the app has taken
 * the same card over; one stray rejection then destroyed a running start.
 * An iPhone reported "Importing a module script failed" on pages that started
 * all the same; what sent it is not known.
 * This hides nothing: every error still reaches the console. It keeps the first
 * failures with their place and the scripts of that moment, and writes the first
 * reason on a failed card. The card's own content stays, so an app that starts
 * after all takes it over whole. The page's guard ends at that handoff, which
 * the app declares by removing `data-shallot-bootstrap`. From there on the app
 * reports failures.
 */
export declare function watchOwnedCard(environment?: {}): {
    errors: any[];
};
/** Inject the static surface once into an HTML document before module scripts. */
export declare function injectBootstrapHtml(html: any): string;
/** Vite hook used by the public game build before any module entry is fetched. */
export declare function bootstrapHtmlPlugin(): {
    name: string;
    transformIndexHtml: {
        order: string;
        handler: typeof injectBootstrapHtml;
    };
};
/** Shared callers use the browser-owned API without importing bootstrap HTML. */
export declare function handoffBootstrap(owner: any): void;
