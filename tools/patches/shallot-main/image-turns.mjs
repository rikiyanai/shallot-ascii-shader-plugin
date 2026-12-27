import {engine,once} from './engine-source.mjs';

/** Every image of a scene waits for the same mipmap program. When it was ready,
 * all of them uploaded and built their smaller sizes in one uninterrupted step.
 * They now take turns, one task each, in the same order. */
const state='        mipLoads: new Map<GPUTextureFormat, Promise<void>>(),\n';
const start='/** Load native-size 2D textures and role-local 1×1 fallbacks.';
const turn=`/** Resolves in a task of its own after every turn asked for before it.
 * The caller checks its signal again, because the World may close meanwhile. */
export function imageTurn(world: World): Promise<void> {
    const state = world.resource(imageTextures);
    state.turn = state.turn.then(
        () =>
            new Promise<void>((next) => {
                const { port1, port2 } = new MessageChannel();
                port1.onmessage = () => {
                    port1.close();
                    next();
                };
                port2.postMessage(0);
            }),
    );
    return state.turn;
}

`;
const waits=[['            await ready;\n            if (world.disposed || signal.aborted) return;\n','decoded image'],
  ['        await ready;\n        if (world.disposed || signal.aborted) return;\n    }\n    const device','level image']];
export function transformImageTurns(source){
  source=once(source,state,state+'        turn: Promise.resolve(),\n','state');
  source=once(source,start,turn+start,'turn');
  for(const [anchor,label] of waits)
    source=once(source,anchor,anchor.replace(/( +)await ready;\n/,(line,indent)=>line+indent+'await imageTurn(world);\n'),label);
  return source;
}
export const imageTurns={files:{[engine+'core/rendering/image.ts']:transformImageTurns}};
