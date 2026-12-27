// What is installed where: the supported packages, the patches and their identity.
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, readdirSync, realpathSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, isAbsolute, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { renderer } from '../../../tools/patches/shallot-main/renderer.mjs';

export const SHALLOT_VERSION = '0.11.1';
/** The range that Shallot 0.11 itself asks for, ~0.12.8: from the first up to, without, the second. */
export const TYPEGPU_RANGE = [[0, 12, 8], [0, 13, 0]];
export const project = fileURLToPath(new URL('../../../', import.meta.url));
export const hash = bytes => createHash('sha256').update(bytes).digest('hex');
export const readJSON = path => JSON.parse(readFileSync(path, 'utf8'));

const own = 'packages/shallot-ascii/', patches = 'tools/patches/shallot-main';
const list = (dir, ext) => readdirSync(resolve(project, dir)).filter(file => file.endsWith(ext)).map(file => dir + '/' + file);
/** Every file that decides what an installation writes. */
export const recipeFiles = () => [...list(patches, '.mjs'), ...list(patches + '/engine', '.ts'), own + 'installer/install.mjs', own + 'installer/recipe.mjs'].sort();
/** The patches a game needs. Our own apps add theirs in tools/install-engine.mjs. */
export const consumer = { patches: renderer, files: recipeFiles };

export const fingerprint = recipe => hash(JSON.stringify(recipe.files().map(file =>
  [file, hash(readFileSync(resolve(project, file), 'utf8').replaceAll('\r\n', '\n'))])));

/** The files a recipe changes or adds, by their path under node_modules. */
export const recipeTargets = recipe => new Set(recipe.patches.flatMap(({ files = {}, adds = {} }) => [...Object.keys(files), ...Object.keys(adds)]));

const packages = { '@dylanebert/shallot/': 'shallot', 'typegpu/': 'typegpu' };
/** A path of a recipe or a receipt. A receipt decides what gets overwritten or
 * deleted, so it can only name files inside the two packages. */
function split(file) {
  const [prefix, name] = Object.entries(packages).find(([start]) => file.startsWith(start)) ?? [];
  const rest = prefix && file.slice(prefix.length);
  if (!rest || !/^[\w@.-]+(\/[\w@.-]+)*$/.test(rest) || rest.split('/').some(part => /^\.+$/.test(part))) throw Error('Not a file of a supported package: ' + file);
  return [name, rest];
}
function inside(root, file) {
  const path = relative(root, file);
  if (isAbsolute(path) || path === '..' || path.startsWith('..' + sep)) throw Error('Dependency outside target: ' + file);
  return file;
}
const order = (a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2];
/** The packages this game resolves. Follows the engine's own resolver, so an
 * isolated Bun install is patched where it is and an ancestor's copy never is. */
export function locate(target) {
  const root = realpathSync(target);
  const modules = inside(root, realpathSync(resolve(root, 'node_modules')));
  const shallot = inside(modules, realpathSync(resolve(root, 'node_modules/@dylanebert/shallot')));
  const typegpu = inside(modules, dirname(realpathSync(createRequire(resolve(shallot, 'package.json')).resolve('typegpu/package.json'))));
  const direct = resolve(root, 'node_modules/typegpu');
  if (existsSync(direct) && realpathSync(direct) !== typegpu) throw Error('Engine and game must resolve the same typegpu installation');
  const versions = { shallot: readJSON(resolve(shallot, 'package.json')).version, typegpu: readJSON(resolve(typegpu, 'package.json')).version };
  return { root, versions, state: resolve(modules, '.shallot-ascii'),
    path(file) {
      const [name, rest] = split(file), dir = { shallot, typegpu }[name], path = resolve(dir, rest);
      inside(dir, realpathSync(dirname(path)));
      return path;
    },
    /** Where the published text of a file is kept. */
    backup(file) {
      split(file);
      return resolve(modules, '.shallot-ascii/original', file);
    } };
}
/** Refuse packages the patches were not written for. */
export function supported({ shallot, typegpu }) {
  if (shallot !== SHALLOT_VERSION) throw Error('This version supports @dylanebert/shallot ' + SHALLOT_VERSION + ', found ' + shallot);
  const parts = /^(\d+)\.(\d+)\.(\d+)$/.exec(typegpu)?.slice(1).map(Number), [first, end] = TYPEGPU_RANGE;
  if (!parts || order(parts, first) < 0 || order(parts, end) >= 0)
    throw Error('This version supports typegpu ' + first.join('.') + ' up to ' + end.join('.') + ', found ' + typegpu);
}
