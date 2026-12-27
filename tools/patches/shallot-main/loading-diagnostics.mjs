/** The loading screen shows a whole error: its message, its causes and its
 * stack. Safari gives a stack that is only a position in the bundle, so the
 * message must not depend on it. */
import { engine, once } from './engine-source.mjs';

const formatter = `function safeDiagnosticString(value: unknown): string {
    try { return String(value); } catch { return "[unprintable diagnostic value]"; }
}

function diagnosticErrorText(error: unknown, seen = new Set<object>(), depth = 0): string {
    if (error === null || (typeof error !== "object" && typeof error !== "function")) return safeDiagnosticString(error);
    if (seen.has(error)) return "[cause cycle]";
    if (depth >= 8) return "[cause depth limit]";
    seen.add(error);
    try {
        const value = error as { name?: unknown; message?: unknown; stack?: unknown; cause?: unknown; errors?: unknown };
        const name = typeof value.name === "string" && value.name ? value.name : "Error";
        const message = typeof value.message === "string" ? value.message : safeDiagnosticString(error);
        const lines = [\`\${name}: \${message}\`];
        if (typeof value.stack === "string" && value.stack) lines.push(\`Stack:\\n\${value.stack}\`);
        if (Array.isArray(value.errors) && value.errors.length) {
            lines.push("Aggregate errors:");
            value.errors.forEach((item, index) => lines.push(\`[\${index}] \${diagnosticErrorText(item, seen, depth + 1)}\`));
        }
        if ("cause" in value && value.cause !== undefined)
            lines.push(\`Cause:\\n\${diagnosticErrorText(value.cause, seen, depth + 1)}\`);
        return lines.join("\\n");
    } catch (cause) {
        return \`[unreadable diagnostic value: \${safeDiagnosticString(cause)}]\`;
    } finally {
        seen.delete(error);
    }
}

function diagnosticText(error: Error): string {
    const ua = typeof navigator !== "undefined" ? navigator.userAgent : "unknown";
    return \`shallot v\${pkg.version}\\n\${diagnosticErrorText(error)}\\n\\nUser agent: \${ua}\`;
}`;
export function transformLoadingDiagnostics(source) {
  source = once(source, `function diagnosticText(error: Error): string {
    const ua = typeof navigator !== "undefined" ? navigator.userAgent : "unknown";
    const stack = error.stack ?? \`\${error.name}: \${error.message}\`;
    return \`shallot v\${pkg.version}\\n\${stack}\\n\\nUser agent: \${ua}\`;
}`, formatter, 'error text');
  source = once(source, '    detail.textContent = `${error.name}: ${error.message}`;',
    '    detail.textContent = diagnosticErrorText(error);', 'error detail');
  // A fault stands above any notice that is still waiting for the first picture.
  return once(source, `function renderEngineError(overlay: HTMLDivElement, error: Error, theme: Theme): void {
    overlay.replaceChildren();`, `function renderEngineError(overlay: HTMLDivElement, error: Error, theme: Theme): void {
    overlay.replaceChildren();
    overlay.dataset.shallotLoadingState = "terminal-error";
    overlay.style.zIndex = "10002";`, 'error screen');
}
export const transformPluginHookCause = source => once(source,
  '    return new Error(`Plugin "${plugin.name}" ${hook} threw: ${detail}`);',
  '    return new Error(`Plugin "${plugin.name}" ${hook} threw: ${detail}`, { cause: error });', 'plugin hook error');
export const loadingDiagnostics = { files: {
  [engine + 'standard/loading/index.ts']: transformLoadingDiagnostics,
  [engine + 'engine/app/index.ts']: transformPluginHookCause,
} };
