/** Stops a build or dev server whose engine is not prepared for the renderer,
 * and watches the startup card of a page that has one. */
import { bootstrapHtmlPlugin } from '../shallot-loading/bootstrap.js';
import { checkInstall, command } from './installer/install.mjs';
import { announceUpdates } from './installer/updates.mjs';
export { SHALLOT_VERSION as SUPPORTED_SHALLOT_VERSION } from './installer/recipe.mjs';

export function verifyInstalledEngineSeam(root = process.cwd()) {
  const status = checkInstall(root);
  return status.ok ? status : { ...status, reason: status.reason + '. Run ' + command };
}

export function shallotAsciiVitePlugin({ root, verifySeam = true, updates = true } = {}) {
  let target;
  return [{
    name: 'shallot-ascii-seam-guard',
    configResolved(config) {
      target = root ?? config.root;
      if (!verifySeam) return;
      const status = verifyInstalledEngineSeam(target);
      if (!status.ok) throw Error('[shallot-ascii] ' + status.reason);
    },
    configureServer(server) {
      if (!updates || !verifySeam) return;
      const { versions } = checkInstall(target);
      if (versions) void announceUpdates(target, versions.shallot, text => server.config.logger.info('[shallot-ascii] ' + text));
    },
  },
  // Without our card: a page of the game that never starts MAIN could not remove it.
  bootstrapHtmlPlugin({ addCard: false })];
}
