/**
 * Loads the text font now and says so on the page when that takes long or
 * fails. Until the font is there the browser draws nothing, then a substitute
 * whose letters have other widths, so the picture is blank or distorted.
 * The notice lies above every loading page and leaves with the World.
 */
export function explainTextFont(document, font, signal, patience = 1000) {
    if (!document.fonts || signal.aborted)
        return;
    let notice;
    const say = (text, role) => {
        if (signal.aborted)
            return;
        if (!notice) {
            notice = document.createElement('div');
            notice.id = 'shallot-font-notice';
            notice.style.cssText = 'position:fixed;top:0;left:0;right:0;z-index:2147483647;padding:6px 12px;background:#fff;color:#111;border-bottom:1px solid #111;font:14px/20px system-ui,sans-serif;text-align:center;pointer-events:none';
            document.body.append(notice);
        }
        notice.setAttribute('role', role);
        notice.textContent = text;
    };
    const slow = setTimeout(() => say('Loading the text font…', 'status'), patience);
    signal.addEventListener('abort', () => { clearTimeout(slow); notice?.remove(); }, { once: true });
    void document.fonts.load(font).then(faces => {
        if (!faces.length)
            throw Error(`No font face matches ${font}`);
        clearTimeout(slow);
        notice?.remove();
    }).catch(error => {
        clearTimeout(slow);
        if (signal.aborted)
            return;
        console.error('MAIN text font failed to load', error);
        say('The text font did not load. A substitute font draws this picture, so shapes are distorted. Reload the page to try again.', 'alert');
    });
}
