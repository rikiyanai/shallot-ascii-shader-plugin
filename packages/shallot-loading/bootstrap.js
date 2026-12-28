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
/** On every script tag of the page as it was built, added by markOwnScripts(). */
const OWN_SCRIPT = 'data-shallot-own';
/**
 * Whether this is a script that could not be loaded and that the page does not
 * need: one that a host, a proxy or an extension added to the built page. The
 * marks of the built page decide, never a name or an address: an own script
 * counts wherever it is hosted, and an added one is not ours because it is on
 * our host. On a page without marks every script is ours. A module that an own
 * script imports fails on that script's tag or as a rejection, so it is ours.
 * Shallot's own startup.js takes any failed module script for a failed start,
 * but only while the card says "loading". So the card says something else until
 * this event has passed the window. The event itself goes on: a script's own
 * onerror may be the only one who can tell that a start failed. Runtime errors
 * and rejections are never judged, whoever caused them.
 * Self-contained: it is emitted inline with the two controllers below.
 */
export function addedScriptFailed(event, card, documentRef) {
    const target = event?.target, aside = 'loading-aside';
    // An error inside the same moment is judged as always.
    if (card?.dataset.state === aside)
        card.dataset.state = 'loading';
    if (target?.tagName !== 'SCRIPT' || event.error || event.message)
        return false;
    if (!documentRef?.querySelector?.('script[data-shallot-own]') || target.hasAttribute('data-shallot-own'))
        return false;
    console.warn(`A script that this page does not need could not be loaded: ${target.src.replace(/[?#].*$/, '')}`);
    if (card?.dataset.state === 'loading') {
        card.dataset.state = aside;
        // The document hears it right after the window; the timer is for an event that another listener stopped.
        const back = () => { documentRef.removeEventListener('error', back, true); clearTimeout(timer); if (card.dataset.state === aside)
            card.dataset.state = 'loading'; };
        const timer = setTimeout(back);
        documentRef.addEventListener('error', back, true);
    }
    return true;
}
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
    const addedFailed = environment.addedScriptFailed ?? addedScriptFailed;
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
        if (addedFailed(event, root, globalRef.document))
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
export const BOOTSTRAP_RUNTIME = `(${startBootstrap.toString()})(document.querySelector('[data-shallot-bootstrap]'),{addedScriptFailed:${addedScriptFailed.toString()}});`;
/**
 * For a page that brings its own first card. Its own guard turns any error into
 * a dead page, drops the reason, and keeps listening after the app has taken
 * the same card over; one stray rejection then destroyed a running start.
 * An iPhone reported "Importing a module script failed" on pages that started
 * all the same; what sent it is not known.
 * This hides nothing: every error still reaches the console. It keeps the first
 * failures with their place and the scripts of that moment, and writes the first
 * reason on a failed card. A script that the page does not need is listed in
 * `added` and is never that reason. The card's own content stays, so an app that starts
 * after all takes it over whole. The page's guard ends at that handoff, which
 * the app declares by removing `data-shallot-bootstrap`. From there on the app
 * reports failures.
 */
export function watchOwnedCard(environment = {}) {
    const windowRef = environment.window ?? globalThis.window;
    const documentRef = environment.document ?? globalThis.document;
    const Observer = environment.MutationObserver ?? globalThis.MutationObserver;
    const now = environment.now ?? (() => performance.now());
    const addedFailed = environment.addedScriptFailed ?? addedScriptFailed;
    const errors = [], added = [], startedAt = now();
    let card, content = [], role, failed = false;
    const findCard = () => card ??= documentRef.querySelector('[data-shallot-bootstrap]');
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
    windowRef.addEventListener('error', event => addedFailed(event, findCard(), documentRef) ? added.length < 20 && added.push(event.target.src.replace(/[?#].*$/, '')) : note('error', event.error ?? (event.message || undefined), event.target, event.filename ? `${event.filename}:${event.lineno}:${event.colno}` : ''), true);
    // The first call puts back a state that is still set aside, before the page's own guard hears the rejection.
    windowRef.addEventListener('unhandledrejection', event => { addedFailed(event, findCard(), documentRef); note('rejection', event.reason); }, true);
    const observer = new Observer(() => {
        if (!findCard())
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
    return windowRef.__shallotStartup = { errors, added };
}
/**
 * Inject the static surface once into an HTML document before module scripts.
 * Only MAIN takes our card away again. With addCard false a page gets no card:
 * one that brings its own is watched, any other stays exactly as it is.
 */
export function injectBootstrapHtml(html, { addCard = true } = {}) {
    if (typeof html !== 'string')
        throw TypeError('Bootstrap HTML must be a string');
    if (html.includes(`id="${BOOTSTRAP_ID}"`) || html.includes(OWNED_CARD_ID))
        return html;
    if (html.includes(`data-shallot-bootstrap`)) {
        // Right after the head tag, or where it would be: HTML may leave it out. Read from the start, so that
        // the same letters in a comment or a script are not taken for it.
        const at = /^(?:\s|<!--[\s\S]*?-->|<[!?][^>]*>|<html(?=[\s>])(?:"[^"]*"|'[^']*'|[^"'>])*>)*(?:<head(?=[\s>])(?:"[^"]*"|'[^']*'|[^"'>])*>)?/i.exec(html)[0].length;
        return `${html.slice(0, at)}<script id="${OWNED_CARD_ID}">(${watchOwnedCard.toString()})({addedScriptFailed:${addedScriptFailed.toString()}});</script>${html.slice(at)}`;
    }
    if (!addCard)
        return html;
    const styled = html.replace(/(<head\b[^>]*>)/i, `$1<style id="${BOOTSTRAP_STYLE_ID}">${BOOTSTRAP_CSS}</style>`);
    const withBody = styled.replace(/(<body\b[^>]*>)/i, `$1${BOOTSTRAP_MARKUP}<script>${BOOTSTRAP_RUNTIME}</script>`);
    if (withBody === styled)
        throw Error('Bootstrap HTML requires a body element');
    return withBody;
}
/** Mark every script tag of the finished page. Only after the bundler: it writes
 * new tags for the modules, and a mark set before that is lost. */
export function markOwnScripts(html) {
    // Whole elements, so that text inside a script is never taken for a tag.
    return html.replace(/<!--(?:-?>|[\s\S]*?--!?>)|<script(?=[\s/>])((?:"[^"]*"|'[^']*'|[^"'>])*)>[\s\S]*?<\/script(?=[\s/>])[^>]*>/gi, (all, attributes) => {
        if (attributes === undefined)
            return all;
        // Names only: the same words inside a value are not a mark.
        const names = attributes.replace(/=\s*(?:"[^"]*"|'[^']*'|[^\s"'>]+)/g, ' ').toLowerCase().split(/[\s/]+/);
        return names.includes(OWN_SCRIPT) ? all : all.replace(/^<script/i, tag => `${tag} ${OWN_SCRIPT}`);
    });
}
/**
 * The one Vite plugin that a page needs. It writes the first card before any
 * module entry is fetched, and marks the scripts of each finished page. The dev
 * server has no finished page: there no script is marked and every one counts.
 * addCard is that of injectBootstrapHtml().
 */
export function bootstrapHtmlPlugin({ addCard = true } = {}) {
    return { name: 'shallot-bootstrap-html', transformIndexHtml: { order: 'pre', handler: html => injectBootstrapHtml(html, { addCard }) },
        generateBundle: { order: 'post', handler(_, bundle) {
                for (const file of Object.values(bundle))
                    if (file.type === 'asset' && /\.html?$/i.test(file.fileName)) {
                        const html = typeof file.source === 'string' ? file.source : new TextDecoder().decode(file.source);
                        // Only a page with our code: any other HTML file keeps its own bytes.
                        if (html.includes(`id="${BOOTSTRAP_ID}"`) || html.includes(OWNED_CARD_ID))
                            file.source = markOwnScripts(html);
                    }
            } } };
}
/** Shared callers use the browser-owned API without importing bootstrap HTML. */
export function handoffBootstrap(owner) {
    try {
        globalThis.__shallotBootstrap?.handoff?.(owner);
    }
    catch { /* A stale static page cannot block the real owner. */ }
}
