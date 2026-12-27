import * as d from "typegpu/data";
import type { World } from "../../engine";
import { GradingConfig } from "./color-grading";
import { composite, fullscreenVertex, tonemappingKernel } from "./tonemapping";
import { tonemappingStateKey, writeGrading } from "./tonemapping-state";

/** Record the camera's display transform of one small target into another. */
export type PaintDisplay = (encoder: GPUCommandEncoder, eid: number, slot: number, input: GPUTextureView, output: GPUTextureView) => void;

/** A primary producer owns its view, so the camera's grading, exposure and tone
 * curve never run for it. This applies the same kernel to the paint such a
 * producer sampled. Color is written display encoded; alpha is left as it is,
 * because it says how much of the surface behind still shows.
 * The device compiles the program off the frame. */
export async function compilePaintDisplay(world: World, format: GPUTextureFormat): Promise<PaintDisplay> {
    const { layout, lut, sampler, agx } = composite(world, "rgba8unorm");
    const made = world.gpu.root
        .createRenderPipeline({ vertex: fullscreenVertex, fragment: tonemappingKernel(layout), targets: { format, writeMask: 7 } })
        .$name("main-paint-display");
    await made.initAsync();
    const pipeline = world.gpu.root.unwrap(made), state = world.resource(tonemappingStateKey), device = world.gpu.device;
    // The engine makes its own only for the views it presents itself.
    const buffers: GPUBuffer[] = [];
    return (encoder, eid, slot, input, output) => {
        let buffer = buffers[slot];
        if (!buffer) {
            buffer = buffers[slot] = device.createBuffer({ label: `main-paint-display-${slot}`, size: d.sizeOf(GradingConfig), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            world.own(buffer);
        }
        writeGrading(world, eid, state, false);
        state.words[28] = 0;
        device.queue.writeBuffer(buffer, 0, state.bytes);
        const pass = encoder.beginRenderPass({ label: "main-paint-display",
            colorAttachments: [{ view: output, loadOp: "load", storeOp: "store" }] });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout: world.gpu.root.unwrap(layout), entries: [
            { binding: 0, resource: input }, { binding: 1, resource: { buffer } },
            { binding: 2, resource: lut }, { binding: 3, resource: sampler }, { binding: 4, resource: agx },
        ] }));
        pass.draw(3);
        pass.end();
    };
}
