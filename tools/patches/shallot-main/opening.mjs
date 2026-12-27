import {engine,once} from './engine-source.mjs';

/** The engine takes the loading screen down before its frame loop starts, so
 * before any picture can exist. A presenter that needs longer, for a font or a
 * program, now holds that step. It is the one place through which every page's
 * loading screen leaves, whether the page brings its own card or not. */
const queue='let buildTail: Promise<void> = Promise.resolve();\n';
const resource=`/**
 * Set by a presenter whose first picture appears only after the frame loop starts. The loading screen
 * stays until the promise resolves or the World closes. \`report\` shows a fault on that screen; a
 * picture that still comes later opens the page.
 */
export const Opening: import("../ecs").Resource<{
    first?: (report: (error: unknown) => void) => Promise<void>;
}> = { create: () => ({}) };

`;
const direct=`        loading?.update(1);
        await loading?.complete?.();
        if (cleanup) {
            await new Promise<void>((r) => requestFrame(() => r()));
            cleanup();
            cleanup = undefined;
        }
`;
const held=`        const first = world.resource(Opening).first;
        if (first && loading) {
            const screen = loading;
            const close = cleanup;
            cleanup = undefined;
            screen.update(1);
            let holds = true;
            const open = (): void => {
                if (!holds) return;
                holds = false;
                close?.();
            };
            const report = (error: unknown): void => {
                if (holds) screen.error?.(error);
            };
            world.signal.addEventListener("abort", open, { once: true });
            // The screen shows a lost device's error from here on.
            if (screen.error)
                void world.gpuIfAvailable?.device.lost.then(() => {
                    holds = false;
                });
            // The screen's own outro belongs after the picture, not before it.
            void first(report)
                .then(() => (holds ? screen.complete?.() : undefined))
                .then(open)
                .catch(report);
        } else {
${direct.replace(/^(?=.)/gm,'    ')}        }
`;
// A World that draws nothing has no page: a server or a thin client beside the
// drawn game. It must not cover that game's page with a screen of its own.
const screen='        loading = config.loading ?? _defaultLoading?.();\n';
const own='        loading = config.loading ?? (config.device || sorted.some((plugin) => plugin.gpu) ? _defaultLoading?.() : undefined);\n';
export const transformAppOpening=source=>once(once(once(source,queue,resource+queue,'resource'),direct,held,'hand-off'),screen,own,'screen');
export const opening={files:{[engine+'engine/app/index.ts']:transformAppOpening}};
