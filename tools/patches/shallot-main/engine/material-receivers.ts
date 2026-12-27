/** Bit of a receiver kind: the caller moves these vertices itself, so the
 * material's own vertex function is not published for them. */
export const POSED_BY_CALLER = 2;
/** Entities that one compiled material program draws together. */
export interface MaterialReceiver {
    readonly mesh: number;
    readonly transparent: boolean;
    /** The caller's own split, as given with the entities. */
    readonly kind: number;
    readonly members: readonly { readonly eid: number }[];
    readonly indexCount: number;
    readonly indexBase: number;
    readonly index: GPUBuffer;
    /** Single-sample color pipeline, already compiled. */
    readonly pipeline: GPURenderPipeline;
    readonly groups: readonly GPUBindGroup[];
    /** The material's own vertex function as callable WGSL, when it has one. */
    readonly shape?: { readonly owner: object; readonly layouts: readonly GPUBindGroupLayout[];
        readonly program: { code: string; entry: string; position?: string } };
}
/** One instanced call. */
export type MaterialReceiverDraw = ReceiverRun<MaterialReceiver>;
type ReceiverRecord = { -readonly [K in keyof (MaterialReceiver & ReceiverGroup)]: (MaterialReceiver & ReceiverGroup)[K] } &
    { ready: boolean; resources: readonly unknown[]; surface?: object; bound?: GPUBindGroup };
type ReceiverCamera = { view: GPUBuffer; stage: Float32Array; engine: Map<GPUBuffer, { inputs: readonly unknown[]; group: GPUBindGroup }>;
    eids?: GPUBuffer; batches: ReceiverBatches<ReceiverRecord> };
const receiverPrograms = { create: () => ({ byMaterial: new WeakMap<CompiledMaterial, { pipeline?: GPURenderPipeline }>(), compiling: 0, errors: [] as unknown[] }) };
/** The single-sample color pipeline once the device has compiled it. The
 * first request starts that work through the late precompile queue, off the
 * frame. A failed compile is listed once for the caller to report. */
function receiverPipeline(world: World, name: string, material: CompiledMaterial, transparent: boolean): GPURenderPipeline | undefined {
    const programs = world.resource(receiverPrograms), known = programs.byMaterial.get(material);
    if (known) return known.pipeline;
    const program: { pipeline?: GPURenderPipeline } = {};
    programs.byMaterial.set(material, program);
    programs.compiling++;
    void precompile(world, precompileScope(world, "main-receiver"), () => ({
        async initAsync() {
            try {
                ensureSingle(world, material);
                const pipeline = (transparent ? material.single!.transparent : material.single!.color)!;
                await pipeline.initAsync();
                program.pipeline = world.gpu.root.unwrap(pipeline);
            } finally {
                programs.compiling--;
            }
        },
    })).catch((error) => {
        program.pipeline = undefined;
        try {
            rethrowMaterialError(name, error);
        } catch (named) {
            programs.errors.push(named);
        }
    });
    return undefined;
}
/** Receiver programs still compiling, and failures the caller has not taken. */
export function materialReceiverWork(world: World): { readonly compiling: number; readonly errors: unknown[] } {
    return world.resource(receiverPrograms);
}
const receiverCameras = { create: () => new Map<number, ReceiverCamera>() };
const receiverView = { bytes: d.sizeOf(ViewUniforms), resolution: d.memoryLayoutOf(ViewUniforms, (view: any) => view.resolution).offset / 4 };

/** Prepare entities for their native material programs, outside the packed
 * draw list. A primary producer skips that list, so nothing here may depend
 * on preprocessing: the transform, instance and parameter tables are uploaded
 * at the head of draw, and this call owns its identity lane and its view.
 * The view is the camera's own at a caller-chosen resolution, which keeps
 * cluster lookup and derivatives right in a smaller target. Shadow maps are
 * not rendered for a primary producer, so the sun arrives unshadowed.
 * `kinds` separates entities the caller treats differently; `distance` orders
 * blended ones. Entities whose inputs or program are not ready are in no draw,
 * so the caller keeps its own drawing of them until they are. */
export function prepareMaterialReceivers(world: World, slot: number, resolution: readonly [number, number], entities: readonly number[],
    kinds: readonly number[], distance: (eid: number) => number): MaterialReceiverDraw[] {
    const cameras = world.resource(receiverCameras), device = world.gpu.device;
    let camera = cameras.get(slot);
    if (!camera && !entities.length) return [];
    const buffer = (label: string, size: number, usage: number) => {
        const made = device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST });
        world.own(made);
        return made;
    };
    if (!camera) {
        camera = { view: buffer("main-receiver-view", receiverView.bytes, GPUBufferUsage.UNIFORM), stage: new Float32Array(receiverView.bytes / 4),
            engine: new Map(), batches: new ReceiverBatches<ReceiverRecord>((traits, images) => ({ ...traits, images, members: [], resources: [], ready: false,
                transparent: traits.alpha === AlphaPipelineKey.Blend || traits.alpha === AlphaPipelineKey.Premultiplied || traits.alpha === AlphaPipelineKey.Multiply,
            }) as unknown as ReceiverRecord) };
        cameras.set(slot, camera);
    }
    const { batches } = camera;
    const registry = world.resource(MaterialTypes), images = world.resource(MaterialBatches).entries;
    const materials = world.storage(MeshMaterial), handles = world.storage(MeshInstance).mesh;
    const transforms = globalTransformTable(world), instances = meshInstanceTable(world);
    const traits = { type: 0, mesh: 0, alpha: 0, cull: 0, kind: 0 }, ids: number[] = [];
    batches.begin();
    for (let i = 0; i < entities.length; i++) {
        const eid = entities[i]!, type = materials.type.get(eid), source = registry.sources[type];
        const transform = transforms.rowIndex(eid), instance = instances.rowIndex(eid);
        if (!registry.types[type] || transform < 0 || instance < 0) continue;
        const row = materials.material.get(eid), fields = images[type]?.fields ?? [], table = source?.table;
        traits.type = type;
        traits.mesh = handles.get(eid);
        traits.alpha = alphaPipelineKey(source?.alphaMode(row) ?? materials.alphaMode.get(eid));
        traits.cull = source ? (source.cullMode?.(row) ?? CullModeCode.Back) : materials.cullMode.get(eid);
        traits.kind = kinds[i]!;
        // Read image ids from the live row. Batches are settled by the
        // preprocessing this path does not run.
        ids.length = fields.length;
        for (let k = 0; k < fields.length; k++) ids[k] = table ? table.view.getInt32(row * table.rowBytes + fields[k]!.offset, true) : -1;
        batches.add(eid, traits, ids, transform, instance);
    }
    const [first, last] = batches.settle(distance), bytes = batches.rows.byteLength;
    if (!bytes || !entities.length) return [];
    const words = receiverView.bytes / 4, grown = camera.eids?.size !== bytes;
    camera.stage.set(world.resource(RenderContext).viewStaging.subarray(slot * words, (slot + 1) * words));
    camera.stage.set(resolution, receiverView.resolution);
    device.queue.writeBuffer(camera.view, 0, camera.stage as Float32Array<ArrayBuffer>);
    if (grown) {
        if (camera.eids) world.retireGpuResource(camera.eids);
        camera.eids = buffer("main-receiver-entities", bytes, GPUBufferUsage.STORAGE);
        device.queue.writeBuffer(camera.eids, 0, batches.rows as Uint32Array<ArrayBuffer>);
    } else if (first < last) device.queue.writeBuffer(camera.eids!, first * 16, batches.rows as Uint32Array<ArrayBuffer>, first * 4, (last - first) * 4);
    let extended = false;
    for (const group of batches.list()) {
        group.ready = bindReceiver(world, slot, camera, group);
        extended ||= group.ready && !!registry.types[group.type]!.instanceData?.length;
    }
    if (extended) uploadInstanceData(world);
    return batches.runs((group) => group.ready);
}
/** Bring one group's bindings and program up to date. False while an input or
 * the program is missing. */
function bindReceiver(world: World, slot: number, camera: ReceiverCamera, group: ReceiverRecord): boolean {
    const root = world.gpu.root, surface = world.resource(MaterialTypes).types[group.type], mesh = world.resource(Meshes).get(group.mesh as MeshHandle);
    if (!surface || !mesh?.position || !mesh.quant || materialAttributeError(mesh, surface)) return false;
    const mask = meshStreamMask(surface, mesh), fields = world.resource(MaterialBatches).entries[group.type]?.fields ?? [];
    const overrides: Record<string, BindResource> = { ...(mesh.bindings as Record<string, BindResource> | undefined), eids: camera.eids! };
    for (const name of Object.keys(surface.layout.attributes)) overrides[name] = mesh.attributes![name] as unknown as BindResource;
    fields.forEach((field, i) => {
        overrides[field.name] = imageTexture(world, group.images[i]!, field);
        overrides[field.sampler] = imageSampler(world, group.images[i]!, field);
    });
    const live = [mesh.vertices, ...receiverResources(world, surface, overrides)];
    if (live.includes(undefined)) return false;
    if (group.surface !== surface || group.resources.length !== live.length || group.resources.some((value, i) => value !== live[i])) {
        const row = world.storage(MeshMaterial).material.get(group.members[0]!.eid);
        const resolved = layoutResources(world, surface.layout.entries as Record<string, object>, overrides, surface, false, row, group.type);
        if (typeof resolved === "string") return false;
        group.surface = surface;
        group.resources = live;
        group.bound = surfaceGroup(world, resolved.values, surface.layout, mesh.vertices);
    }
    const material = getCompiledMaterial(world, surface.name, group.alpha, group.cull, mask) ??
        compileMaterial(world, surface, meshInstanceTable(world).capacity, group.alpha, group.cull, mask);
    const pipeline = receiverPipeline(world, surface.name, material, group.transparent);
    if (!pipeline) return false;
    group.pipeline = pipeline;
    group.groups = [receiverEngineGroup(world, slot, root.unwrap(mesh.quant), camera), shadowGroup(world), group.bound!];
    group.index = root.unwrap(mesh.indices);
    group.indexCount = mesh.indexCount;
    group.indexBase = mesh.indexBase;
    const shape = surface.vertex && !(group.kind & POSED_BY_CALLER) ? materialGeometryStage(world, material) : undefined;
    group.shape = shape && { owner: surface, layouts: shape.layouts, program: shape.vertexProgram };
    return true;
}
/** Identities behind one material group, without creating a texture view. */
function receiverResources(world: World, surface: MaterialType<any, any, any>, overrides: Record<string, BindResource>): unknown[] {
    const bindings = surface.bindings?.(world);
    return Object.entries(surface.layout.entries as Record<string, object>)
        .filter(([name, entry]) => entry && name !== "vertices")
        .map(([name]) => overrides[name] ?? materialResource(world, name, surface, bindings));
}
/** Encode prepared draws into one color and depth target. Opaque programs
 * write depth in any order; blended ones composite in the order given. The
 * color target accumulates premultiplied radiance and coverage. */
export function drawMaterialReceivers(world: World, eid: number, view: View, pass: GPURenderPassEncoder, draws: readonly MaterialReceiverDraw[]): void {
    const fog = fogSource(world);
    for (const { group: receiver, first, count } of draws) {
        pass.setPipeline(receiver.pipeline);
        receiver.groups.forEach((group, index) => pass.setBindGroup(index, group));
        if (receiver.transparent && fog) pass.setBindGroup(3, fog.bindGroup(world, eid, view));
        pass.setIndexBuffer(receiver.index, "uint32");
        pass.drawIndexed(receiver.indexCount, count, receiver.indexBase, 0, first);
    }
}
/** The camera's engine group with this pass's own view. Screen-space inputs
 * at the camera's full resolution cannot be read here, so each binds its
 * neutral stub. */
function receiverEngineGroup(world: World, slot: number, quant: GPUBuffer, camera: ReceiverCamera): GPUBindGroup {
    const textures = world.resource(prepassTextures);
    const values = { frame: world.resource(Frame).buffer!, view: camera.view, lighting: viewLighting(world, world.resource(RenderContext).viewBuffers[slot]!),
        pointLights: world.resource(LightCull).lights!, meshQuant: quant, ambientOcclusion: ssaoTexture(world, undefined),
        prepassDepth: textures.stubDepth!, prepassNormal: textures.stubNormal! };
    const inputs = Object.values(values), cached = camera.engine.get(quant);
    if (cached && cached.inputs.every((value, i) => value === inputs[i])) return cached.group;
    const group = world.gpu.root.unwrap(world.gpu.root.createBindGroup(engineLayout, values));
    camera.engine.set(quant, { inputs, group });
    return group;
}
