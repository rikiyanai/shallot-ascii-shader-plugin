/**
 * The first-paint bootstrap surface. This is deliberately smaller than the
 * real Shallot loader: it exists before any module can run, reports only wall
 * elapsed time, and yields exactly once to the existing loader/frame notice.
 *
 * The browser copy is emitted inline by injectBootstrapHtml(), so a failed
 * module fetch can leave a useful error instead of a blank canvas. Keep the
 * controller self-contained; BOOTSTRAP_RUNTIME is generated from it below.
 */
export const BOOTSTRAP_ID = 'shallot-bootstrap';
export const BOOTSTRAP_STYLE_ID = 'shallot-bootstrap-style';
const OWNED_CARD_ID = 'shallot-startup-watch';
export const BOOTSTRAP_CSS = `#${BOOTSTRAP_ID}{position:fixed;inset:0;z-index:10001;display:flex;align-items:center;justify-content:center;box-sizing:border-box;padding:16px;background:#fff;color:#111;font:16px/1.4 'Xanh Mono',Consolas,monaco,monospace;letter-spacing:0;pointer-events:none}
#${BOOTSTRAP_ID} [data-shallot-bootstrap-status]{margin:0;max-width:min(70ch,calc(100vw - 32px));white-space:pre-wrap;text-align:center}
#${BOOTSTRAP_ID} [data-shallot-bootstrap-error]{margin:12px 0 0;max-width:min(90ch,calc(100vw - 32px));max-height:45vh;overflow:auto;white-space:pre-wrap;text-align:left;border:2px solid #000;padding:10px;pointer-events:auto}
#${BOOTSTRAP_ID}[data-state="error"]{pointer-events:auto}`;
export const BOOTSTRAP_MARKUP = `<section id="${BOOTSTRAP_ID}" data-shallot-bootstrap data-state="loading" role="status" aria-live="polite" aria-busy="true"><p data-shallot-bootstrap-status>Loading MAIN… elapsed 0.0s</p><pre data-shallot-bootstrap-error role="alert" hidden></pre></section>`;
/**
 * Attach the first-paint controller to an already-emitted bootstrap element.
 * The optional environment is used only by focused DOM tests; the generated
 * browser call uses the real global window, timers and clock.
 */
export function startBootstrap(root, environment = {}) {
    if (!root)
        return null;
    const windowRef = environment.window ?? globalThis.window;
    const globalRef = environment.global ?? globalThis;
    const now = environment.now ?? Date.now;
    const setIntervalRef = environment.setInterval ?? globalThis.setInterval;
    const clearIntervalRef = environment.clearInterval ?? globalThis.clearInterval;
    const status = root.querySelector('[data-shallot-bootstrap-status]');
    const error = root.querySelector('[data-shallot-bootstrap-error]');
    if (!status || !error)
        return null;
    const startedAt = now();
    let done = false, failed = false, timer;
    const text = value => {
        try {
            const message = value instanceof Error ? value.message : value?.message ?? String(value);
            const clean = String(message ?? '').trim();
            return (clean || 'MAIN module failed to load').slice(0, 4096);
        }
        catch {
            return 'MAIN module failed to load';
        }
    };
    const moduleSource = target => {
        const source = target?.src ?? target?.getAttribute?.('src');
        if (!source)
            return 'MAIN module failed to load';
        try {
            const base = globalRef.document?.baseURI ?? globalRef.location?.href;
            const url = new URL(source, base);
            // A module URL identifies the failing bundle, but query/hash material
            // can carry credentials or cache tokens and is not part of the cause.
            url.username = '';
            url.password = '';
            url.search = '';
            url.hash = '';
            return `MAIN module failed to load\n${url.href}`.slice(0, 4096);
        }
        catch {
            return `MAIN module failed to load\n${String(source).replace(/[?#].*$/, '')}`.slice(0, 4096);
        }
    };
    const tick = () => { if (!done && !failed)
        status.textContent = `Loading MAIN… elapsed ${(Math.max(0, now() - startedAt) / 1000).toFixed(1)}s`; };
    const removeListeners = () => {
        if (timer !== undefined)
            clearIntervalRef(timer);
        windowRef?.removeEventListener?.('error', onError, true);
        windowRef?.removeEventListener?.('unhandledrejection', onRejection, true);
    };
    const api = {
        startedAt,
        handoff(owner) {
            // A failed static page remains the honest owner until a caller has
            // appended its real loading/notice owner. Requiring that owner here
            // prevents an early recovery call from hiding the only error surface.
            if (done || !owner || owner.hidden === true || owner.isConnected === false)
                return false;
            done = true;
            removeListeners();
            root.setAttribute('aria-busy', 'false');
            root.remove();
            return true;
        },
        fail(reason) {
            if (done || failed)
                return;
            failed = true;
            removeListeners();
            root.dataset.state = 'error';
            root.setAttribute('aria-busy', 'false');
            status.textContent = 'MAIN · ERROR';
            error.hidden = false;
            error.textContent = text(reason);
        },
    };
    const onError = event => {
        // Resource errors from unrelated images must not replace startup state;
        // module-script errors and runtime errors have either SCRIPT targets or an
        // Error/message payload.
        const target = event?.target;
        if (target && target.tagName && target.tagName !== 'SCRIPT' && !event.error && !event.message)
            return;
        const errorMessage = typeof event?.error === 'string' ? event.error : event?.error?.message;
        const eventMessage = typeof event?.message === 'string' ? event.message : '';
        const reason = String(errorMessage ?? eventMessage).trim() ? (event?.error ?? eventMessage) : moduleSource(target);
        api.fail(reason);
    };
    const onRejection = event => api.fail(event?.reason ?? 'MAIN module failed to load');
    globalRef.__shallotBootstrap = api;
    tick();
    if (setIntervalRef)
        timer = setIntervalRef(tick, 250);
    windowRef?.addEventListener?.('error', onError, true);
    windowRef?.addEventListener?.('unhandledrejection', onRejection, true);
    return api;
}
/** Inline browser source for pages that have not loaded any module yet. */
export const BOOTSTRAP_RUNTIME = `(${startBootstrap.toString()})(document.querySelector('[data-shallot-bootstrap]'));`;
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
export function watchOwnedCard(environment = {}) {
    const windowRef = environment.window ?? globalThis.window;
    const documentRef = environment.document ?? globalThis.document;
    const Observer = environment.MutationObserver ?? globalThis.MutationObserver;
    const now = environment.now ?? (() => performance.now());
    const errors = [], startedAt = now();
    // Status 0 is a request that failed or whose answer the page may not read.
    const scripts = () => (windowRef.performance?.getEntriesByType?.('resource') ?? []).filter(entry => /\.(m?js|ecma|ts)([?#]|$)|@vite/.test(entry.name))
        .slice(-20).map(entry => `${entry.name.replace(/[?#].*$/, '')} ${entry.initiatorType} ${entry.responseStatus ?? '?'}`);
    const note = (kind, reason, target, place = '') => {
        if (errors.length >= 20)
            return; // The first ones tell the cause.
        const source = String(target?.src ?? target?.href ?? '').replace(/[?#].*$/, '');
        const message = String(reason?.message ?? reason ?? (source ? `could not load ${source}` : 'no reason given'));
        errors.push({ kind, ms: Math.round(now() - startedAt), message: message.slice(0, 1000), stack: String(reason?.stack ?? '').slice(0, 2000), place,
            scripts: errors.length ? undefined : scripts() });
    };
    windowRef.addEventListener('error', event => note('error', event.error ?? (event.message || undefined), event.target, event.filename ? `${event.filename}:${event.lineno}:${event.colno}` : ''), true);
    windowRef.addEventListener('unhandledrejection', event => note('rejection', event.reason), true);
    let card, content = [], role, failed = false;
    const observer = new Observer(() => {
        card ??= documentRef.querySelector('[data-shallot-bootstrap]');
        if (!card)
            return;
        if (!card.isConnected)
            observer.disconnect();
        else if (!card.hasAttribute('data-shallot-bootstrap')) {
            observer.disconnect();
            if (failed) {
                card.replaceChildren(...content);
                card.removeAttribute('aria-label');
                card.setAttribute('role', role);
            }
            card.dataset.state = 'running';
        }
        else if (card.dataset.state !== 'error') {
            content = [...card.childNodes];
            role = card.getAttribute('role') ?? 'status';
        }
        else if (!failed) {
            failed = true;
            const reason = documentRef.createElement('pre'), kept = documentRef.createElement('div');
            reason.style.cssText = 'white-space:pre-wrap;overflow-wrap:anywhere;text-align:left;user-select:text';
            reason.textContent = errors[0]?.message ?? '';
            kept.hidden = true;
            kept.append(...content);
            card.append(reason, kept);
        }
    });
    observer.observe(documentRef, { childList: true, subtree: true, attributes: true, attributeFilter: ['data-shallot-bootstrap', 'data-state'] });
    return windowRef.__shallotStartup = { errors };
}
/** Inject the static surface once into an HTML document before module scripts. */
export function injectBootstrapHtml(html) {
    if (typeof html !== 'string')
        throw TypeError('Bootstrap HTML must be a string');
    if (html.includes(`id="${BOOTSTRAP_ID}"`) || html.includes(OWNED_CARD_ID))
        return html;
    if (html.includes(`data-shallot-bootstrap`)) {
        const watched = html.replace(/(<head\b[^>]*>)/i, (_, head) => `${head}<script id="${OWNED_CARD_ID}">(${watchOwnedCard.toString()})();</script>`);
        if (watched === html)
            throw Error('Bootstrap HTML requires a head element');
        return watched;
    }
    const styled = html.replace(/(<head\b[^>]*>)/i, `$1<style id="${BOOTSTRAP_STYLE_ID}">${BOOTSTRAP_CSS}</style>`);
    const withBody = styled.replace(/(<body\b[^>]*>)/i, `$1${BOOTSTRAP_MARKUP}<script>${BOOTSTRAP_RUNTIME}</script>`);
    if (withBody === styled)
        throw Error('Bootstrap HTML requires a body element');
    return withBody;
}
/** Vite hook used by the public game build before any module entry is fetched. */
export function bootstrapHtmlPlugin() {
    return { name: 'shallot-bootstrap-html', transformIndexHtml: { order: 'pre', handler: injectBootstrapHtml } };
}
/** Shared callers use the browser-owned API without importing bootstrap HTML. */
export function handoffBootstrap(owner) {
    try {
        globalThis.__shallotBootstrap?.handoff?.(owner);
    }
    catch { /* A stale static page cannot block the real owner. */ }
}
