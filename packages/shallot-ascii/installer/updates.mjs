// Says when Shallot has a newer release. It only ever prints: what runs is
// what the game's own package.json asks for.
//
// The answer comes from a file that is refreshed about once a day, beside the
// start and never before it, so a start neither waits for the network nor
// fails without it.
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { SHALLOT_VERSION } from './recipe.mjs';

const latestRelease = 'https://registry.npmjs.org/@dylanebert%2fshallot/latest';
const day = 24 * 60 * 60 * 1000;
const file = target => resolve(target, 'node_modules/.cache/shallot-ascii/latest-shallot.json');
const off = env => !!(env.SHALLOT_ASCII_NO_UPDATE_CHECK || env.NO_UPDATE_NOTIFIER || env.CI);

function known(target) {
  try {
    const { checked, latest } = JSON.parse(readFileSync(file(target), 'utf8'));
    return { checked: Number(checked) || 0, latest: parts(latest) ? latest : undefined };
  } catch {
    return { checked: 0 };
  }
}
const parts = version => /^(\d+)\.(\d+)\.(\d+)$/.exec(version ?? '')?.slice(1).map(Number);
function newer(a, b) {
  const x = parts(a), y = parts(b);
  if (!x || !y) return false;
  const at = x.findIndex((n, i) => n !== y[i]);
  return at >= 0 && x[at] > y[at];
}

/** One line about a newer Shallot than the installed one, from the last check. */
export function updateNotice(target, installed, { env = process.env, supported = SHALLOT_VERSION,
  update = 'Change the version in package.json, install, then run shallot-ascii install.' } = {}) {
  if (off(env)) return;
  const { latest } = known(target);
  if (!newer(latest, installed)) return;
  return `Shallot ${latest} is available. Installed: ${installed}. Supported by this renderer: ${supported}. ` +
    (newer(latest, supported) ? 'Keep the installed version until the renderer supports the new one.'
      : update);
}

/** Ask the npm registry and keep the answer. Never throws; a failed check
 * counts as one, so that a machine without network does not ask at every start. */
export async function refreshLatest(target, { fetch = globalThis.fetch, now = Date.now(), timeout = 5000 } = {}) {
  let { latest } = known(target);
  try {
    const reply = await fetch(latestRelease, { signal: AbortSignal.timeout(timeout), headers: { accept: 'application/json' } });
    const { version } = reply.ok ? await reply.json() : {};
    if (parts(version)) latest = version;
  } catch { /* Offline. The next check is a day away. */ }
  try {
    const path = file(target), temp = path + '.' + process.pid + '.tmp';
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(temp, JSON.stringify({ checked: now, latest }));
    renameSync(temp, path);
  } catch { /* A read-only install has no cache and no notice. */ }
}

export const checkIsDue = (target, { env = process.env, now = Date.now() } = {}) => !off(env) && now - known(target).checked > day;

/** For a dev server: say what the last check found, and a new answer when it
 * comes. The start does not wait for the returned promise. */
export function announceUpdates(target, installed, say, options) {
  let said;
  const announce = () => {
    const notice = updateNotice(target, installed, options);
    if (notice && notice !== said) say(said = notice);
  };
  announce();
  return checkIsDue(target, options) ? refreshLatest(target, options).then(announce) : Promise.resolve();
}

/** For a program that ends at once: a process of its own does the asking. */
export function refreshLater(target, options) {
  if (!checkIsDue(target, options)) return;
  try {
    const child = spawn(process.execPath, [fileURLToPath(import.meta.url), target], { detached: true, stdio: 'ignore', windowsHide: true });
    child.on('error', () => {});
    child.unref();
  } catch { /* No notice then. */ }
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url) && process.argv[2]) await refreshLatest(process.argv[2]);
