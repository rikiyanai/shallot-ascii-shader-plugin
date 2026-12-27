import {engine,once} from './engine-source.mjs';

/** The engine asks for a device and nothing ever closes it: disposing a World
 * releases its buffers, while the browser keeps the device until the garbage
 * collector finds it. The World that acquired a device now closes it, as its
 * last step. A device that a host passed in stays the host's.
 *
 * `World.dispose()` is the one way to close an app: plugins clean up first, in
 * reverse, while their World still answers. An app that is still starting stops
 * at its next step with the World's abort reason, and a glTF load stops with
 * its requests. */
const attach='    attachGpu(compute: WorldGpu): void {\n        this._gpu = compute;\n    }';
const attachOwned=`    attachGpu(compute: WorldGpu, ownsDevice = false): void {
        this._gpu = compute;
        this._ownsDevice = ownsDevice;
        if (this._disposed) this.closeOwnedDevice();
    }

    private closeOwnedDevice(): void {
        if (!this._ownsDevice) return;
        this._ownsDevice = false;
        this._gpu!.device.destroy();
    }`;
const field='    private _gpu: WorldGpu | undefined;\n';
const disposal='        if (this._disposed) return;\n        this._disposed = true;\n        this._controller?.abort();\n';
const closing=`        // A plugin may close the World from its own clean-up. That call must not
        // take the World away from the plugins that still have to clean up.
        if (this._disposed || this._closing) return;
        this._closing = true;
        try {
            this.disposePlugins?.();
        } catch (err) {
            console.error("World.dispose: the plugin clean-up threw:", err);
        }
        this._disposed = true;
        this._controller?.abort();
`;
const released='                console.error("World.dispose: GPU resource release threw:", err);\n            }\n        }\n        this._gpuResources.clear();\n';

export function transformWorldDeviceLifetime(source){
  source=once(source,field,`${field}    private _ownsDevice = false;\n    private _closing = false;\n    /** @internal The app's plugin clean-up, run once before anything else closes. */
    disposePlugins: (() => void) | undefined;\n`,'field');
  source=once(source,disposal,closing,'plugin clean-up');
  source=once(source,attach,attachOwned,'attachment');
  return once(source,released,`${released}        // Last: readbacks are settled, clean-ups ran, and no later frame can start.\n        this.closeOwnedDevice();\n`,'disposal');
}
const step='            world.signal.throwIfAborted();\n',stop='        world.signal.throwIfAborted();\n';
const created='        world = new World({ pixelRatio: config.pixelRatio });\n';
const appSteps=[
 ['app attachment','            world.attachGpu(compute);\n',`            world.attachGpu(compute, config.device === undefined);\n${step}`],
 ['app creation',created,`${created}        world.disposePlugins = () => {
            for (let i = initialized.length - 1; i >= 0; i--) {
                try {
                    initialized[i].dispose?.(world);
                } catch (err) {
                    console.error(\`Plugin "\${initialized[i].name}" threw during dispose:\`, err);
                }
            }
        };
`],
 ['plugin step','            loading?.update((i + 1) / total);\n',`${step}            loading?.update((i + 1) / total);\n`],
 ['warm step','        beforeHandoff?.(world);\n',`${stop}        beforeHandoff?.(world);\n`],
 ['handoff step','        userTimingMark(HANDOFF_MARK);\n',`${stop}        userTimingMark(HANDOFF_MARK);\n`],
 ['app disposal',`                disposed = true;
                for (let i = sorted.length - 1; i >= 0; i--) {
                    try {
                        sorted[i].dispose?.(world);
                    } catch (err) {
                        console.error(\`Plugin "\${sorted[i].name}" threw during dispose:\`, err);
                    }
                }
`,'                disposed = true;\n                // The World runs the plugin clean-up first.\n'],
 ['failed start',`        // Report cleanup failures without masking the build error or skipping remaining cleanup.
        for (let i = initialized.length - 1; i >= 0; i--) {
            try {
                initialized[i].dispose?.(world);
            } catch (err) {
                console.error(\`Plugin "\${initialized[i].name}" threw during cleanup:\`, err);
            }
        }
`,`        // The host closed this World while it started. What failed after that is
        // a consequence, and the closed page needs no error screen.
        if (world?.disposed) throw world.signal.reason;
        // Report cleanup failures without masking the build error or skipping remaining cleanup.
`],
];
export function transformAppDeviceLifetime(source){
  for(const [label,anchor,replacement] of appSteps)source=once(source,anchor,replacement,label);
  return source;
}
const load='    const scene = await loadGltf(url);\n';
const prepare='    await Promise.all([prepareImages(world), preparePipelines(world)]);\n';
export const transformGltfLifetime=source=>once(once(source,prepare,`    await Promise.all([prepareImages(world), preparePipelines(world)]).catch((error) => {
        // The World closed meanwhile: its compiles fail as a consequence.
        signal.throwIfAborted();
        throw error;
    });
    signal.throwIfAborted();
`,'glTF preparation'),load,`    const signal = world.signal;
    const scene = await loadGltf(url, ((input: RequestInfo | URL, init?: RequestInit) =>
        fetch(input, { ...init, signal })) as typeof fetch);
    signal.throwIfAborted();
`,'glTF load');
export const deviceLifetime={files:{
  [engine+'engine/ecs/world.ts']:transformWorldDeviceLifetime,
  [engine+'engine/app/index.ts']:transformAppDeviceLifetime,
  [engine+'extras/gltf/scene.ts']:transformGltfLifetime,
}};
