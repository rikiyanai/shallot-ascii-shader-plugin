// Everything MAIN needs from the engine that 0.11 does not publish, in order.
import { primaryRenderer } from './primary-renderer.mjs';
import { meshSource } from './mesh-source.mjs';
import { materialReceivers } from './material-receivers.mjs';
import { vertexPoseProgram } from './vertex-pose-program.mjs';
import { paintDisplay } from './paint-display.mjs';
import { sourceLines } from './source-lines.mjs';
import { periodicPrimitives } from './periodic-primitives.mjs';
import { deviceLifetime } from './device-lifetime.mjs';
import { opening } from './opening.mjs';
import { imageTurns } from './image-turns.mjs';
import { loadingDiagnostics } from './loading-diagnostics.mjs';

// The device lifetime gives the glTF loader the abort signal that the mesh steps check.
export const renderer = [primaryRenderer, deviceLifetime, opening, loadingDiagnostics,
  meshSource, imageTurns, periodicPrimitives, materialReceivers, vertexPoseProgram, paintDisplay, sourceLines];
