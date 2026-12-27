// When the loading page gives way to the first picture.
/** Opens the page once nothing is awaited, or `limit` milliseconds after the
 * first page that could have opened it. A program that never becomes ready
 * must not keep the loading page up. Call it at every published page.
 * Text stays invisible while its font loads, so fonts come first, up to
 * `fontLimit`; by then the browser draws a substitute. A font that fails also
 * ends the wait. `signal` ends the gate: a closed World never opens a page. */
export function openingGate(open, waiting, limit = 3000, { fonts, fontLimit = 10000, signal } = {}) {
    let timer, late = false;
    let fontTimer, fontLate = false, asked = false;
    signal?.addEventListener('abort', () => { clearTimeout(timer); clearTimeout(fontTimer); }, { once: true });
    return function check() {
        if (signal?.aborted)
            return;
        if (fonts?.status === 'loading' && !fontLate) {
            fontTimer ??= setTimeout(() => { fontLate = true; check(); }, fontLimit);
            if (!asked) {
                asked = true;
                void fonts.ready.then(() => { asked = false; check(); });
            }
            return;
        }
        clearTimeout(fontTimer);
        if (late || !waiting()) {
            clearTimeout(timer);
            open();
            return;
        }
        timer ??= setTimeout(() => { late = true; open(); }, limit);
    };
}
/** The first picture of one World. `wait` starts at the hand-off from the
 * loading screen; without a picture by `limit` it reports what is known. */
export function firstPicture(signal, faults, limit = 15000) {
    let seen;
    const picture = new Promise(done => { seen = done; });
    return { seen, wait(report) {
            const timer = setTimeout(() => {
                const error = Error([`MAIN drew no picture within ${limit / 1000} s.`, ...faults()].join('\n'));
                console.error(error);
                report(error);
                // MAIN's own card, where a page has it, lies above the engine's screen.
                globalThis.__shallotBootstrap?.fail(error);
            }, limit);
            signal.addEventListener('abort', () => clearTimeout(timer), { once: true });
            return picture.then(() => clearTimeout(timer));
        } };
}
