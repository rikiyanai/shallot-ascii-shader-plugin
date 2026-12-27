// Install, check and uninstall the engine patches of one game.
//
// node_modules/.shallot-ascii holds the published text of every patched file
// and a receipt. A new installation always starts from that published text, so
// it never patches a patch, and uninstalling puts the same bytes back.
//
// Before the first change the receipt says what is about to be written, as
// `pending`. A process that is killed at any point therefore leaves files that
// the next install finishes and the next uninstall undoes.
import { randomUUID } from 'node:crypto';
import { hostname } from 'node:os';
import { existsSync, lstatSync, mkdirSync, readFileSync, renameSync, rmdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { applyPatches } from '../../../tools/patches/shallot-main/engine-source.mjs';
import { consumer, fingerprint, hash, locate, recipeTargets, supported } from './recipe.mjs';

const schema = 'shallot-ascii-install.v3';
export const command = './node_modules/.bin/shallot-ascii install';

function read(path) {
  const stat = lstatSync(path, { throwIfNoEntry: false });
  if (!stat) return null;
  if (!stat.isFile()) throw Error('Expected a regular file: ' + path);
  return readFileSync(path);
}
/** Used under the lock only, so one that is already there was left by a crash. */
const sibling = path => path + '.shallot-ascii.tmp';
const same = (a, b) => a === b || !!a && !!b && a.equals(b);
function replace(path, bytes) {
  if (bytes === null) return rmSync(path);
  mkdirSync(dirname(path), { recursive: true });
  // A Bun package file can share its inode with other projects and the
  // download cache. A fresh sibling + rename changes only this link.
  const temp = sibling(path);
  try {
    writeFileSync(temp, bytes, { flag: 'wx' });
    renameSync(temp, path);
  } finally {
    rmSync(temp, { force: true });
  }
}
/** Whether the process that wrote a lock is gone. Only this machine can tell. */
function abandoned(lock) {
  let owner;
  try { owner = JSON.parse(lock.toString('utf8')); } catch { return false; }
  if (owner?.host !== hostname() || !Number.isInteger(owner.pid) || owner.pid <= 0) return false;
  try { process.kill(owner.pid, 0); return false; } catch (error) { return error.code === 'ESRCH'; }
}
/** Take the lock, also from a process that died with it. Returns its release. */
function acquire(state) {
  mkdirSync(state, { recursive: true });
  const lock = resolve(state, 'lock'), id = randomUUID();
  const token = Buffer.from(JSON.stringify({ pid: process.pid, host: hostname(), started: new Date(), id }));
  const release = () => { if (read(lock)?.equals(token)) rmSync(lock); };
  const create = path => {
    try { writeFileSync(path, token, { flag: 'wx' }); return true; } catch (error) { if (error.code === 'EEXIST') return false; throw error; }
  };
  if (create(lock)) return release;
  const held = read(lock);
  if (held && abandoned(held)) {
    // Two installers can find the same dead lock. One of them gets the claim
    // on exactly that lock, and it replaces the lock only if it is still there.
    const claim = lock + '.' + hash(held).slice(0, 16);
    if (create(claim)) {
      let taken = false;
      try { if (taken = same(read(lock), held)) renameSync(claim, lock); } finally { if (!taken) rmSync(claim, { force: true }); }
      if (taken) return release;
    }
  }
  throw Error('Installation locked: ' + lock + '. Retry after the other installer exits. ' +
    'If no installer is running, remove this stale lock and run the command again.');
}
/** Write a whole plan of `{path, before, after}` or none of it. A second
 * installer finds the lock, and a file that changed since it was read stops
 * the plan. `verify` may still refuse the result. An entry with `record` tells
 * how to undo the others, so it stays when one of them could not be undone. */
export function publish(state, plan, verify) {
  const release = acquire(state), applied = [];
  try {
    for (const { path } of plan) rmSync(sibling(path), { force: true });
    for (const entry of plan) {
      const { path, before, after } = entry;
      if (!same(read(path), before)) throw Error('File changed during install: ' + path);
      if (same(before, after)) continue;
      replace(path, after);
      applied.push(entry);
    }
    verify();
  } catch (error) {
    const failures = [];
    for (const { path, before, after, record } of applied.reverse()) {
      if (record && failures.length) continue;
      try {
        // An editor or package manager need not respect our lock. A
        // changed or removed output is no longer ours to roll back.
        if (!same(read(path), after)) throw Error('concurrent change preserved');
        replace(path, before);
      } catch (cause) {
        failures.push(new Error(path + ': ' + cause.message, { cause }));
      }
    }
    if (failures.length) throw new AggregateError([error, ...failures],
      error.message + '. Rollback incomplete: ' + failures.map(failure => failure.message).join(', '));
    throw error;
  } finally {
    release();
  }
}

/** What the last installation left, against the packages of now. `published`
 * is a file's text before any patch, or null for a file that a patch added. */
function inspect(target) {
  const place = locate(target), receiptPath = resolve(place.state, 'receipt.json'), bytes = read(receiptPath);
  const receipt = bytes && JSON.parse(bytes.toString('utf8'));
  if (receipt && receipt.schema !== schema) throw Error('Unknown installation receipt ' + receiptPath);
  if (!receipt && read(resolve(place.state, '../.shallot-ascii-install.json')))
    throw Error('An earlier version patched these packages without keeping their published files. Delete node_modules and install the dependencies again');
  const files = Object.entries(receipt?.files ?? {}).map(([file, { original, patched, previous }]) => {
    const path = place.path(file), backup = place.backup(file), now = read(path), id = now && hash(now);
    // A package manager that ran since has put a published file back: the same
    // one, or that of the version it installed.
    const other = receipt[file.startsWith('typegpu/') ? 'typegpu' : 'shallot'] !== place.versions[file.startsWith('typegpu/') ? 'typegpu' : 'shallot'];
    const state = other || id === original ? 'published' : id === patched || receipt.pending && id === previous ? 'patched' : 'edited';
    return { file, path, backup, now, original, state };
  });
  return { place, receipt, receiptPath, receiptBytes: bytes, files };
}
function publishedCopy({ backup, original }) {
  const kept = original === null ? null : read(backup);
  if (original !== null && (!kept || hash(kept) !== original)) throw Error('Missing or damaged published copy ' + backup + '. Reinstall the dependencies');
  return kept;
}
/** The published bytes behind each file of the last installation. */
function restore({ files }) {
  return new Map(files.map(entry => {
    const { file, path, now, state } = entry;
    if (state === 'edited') throw Error('Unrecognized local edits to ' + path + '. Restore the published file or reinstall the dependencies');
    return [file, state === 'published' ? now : publishedCopy(entry)];
  }));
}

export function checkInstall(target, recipe = consumer) {
  try {
    const { place, receipt, receiptPath, files } = inspect(target);
    supported(place.versions);
    if (!receipt) throw Error('The engine is not prepared');
    if (receipt.pending) throw Error('The last installation did not finish');
    const expected = fingerprint(recipe);
    if (receipt.fingerprint !== expected || receipt.shallot !== place.versions.shallot || receipt.typegpu !== place.versions.typegpu)
      throw Error('The engine was prepared by another version');
    const targets = recipeTargets(recipe);
    if (files.length !== targets.size || !files.every(({ file }) => targets.has(file))) throw Error('The installation receipt is incomplete');
    const changed = files.find(({ state }) => state !== 'patched');
    if (changed) throw Error('Modified patched file ' + changed.path);
    files.forEach(publishedCopy);
    return { ok: true, fingerprint: expected, receiptPath, versions: place.versions };
  } catch (error) {
    return { ok: false, reason: error.message };
  }
}

/** Patch the engine, or bring an older installation up to date. */
export function install(target, recipe = consumer) {
  const last = inspect(target), { place, receiptPath, receiptBytes } = last;
  supported(place.versions);
  const key = fingerprint(recipe), published = restore(last);
  const text = file => {
    const bytes = published.has(file) ? published.get(file) : read(place.path(file));
    return bytes?.toString('utf8');
  };
  const patched = applyPatches(recipe.patches, text);
  const plan = [], copies = [], files = {}, pending = {};
  for (const file of new Set([...published.keys(), ...patched.keys()])) {
    const path = place.path(file), before = read(path);
    const original = published.has(file) ? published.get(file) : before;
    const next = patched.get(file), after = next ? Buffer.from(next.text) : original;
    plan.push({ path, before, after });
    const backup = place.backup(file);
    copies.push({ path: backup, before: read(backup), after: next ? original : null });
    if (next) files[file] = { original: original && hash(original), patched: hash(after) };
    pending[file] = { original: original && hash(original), patched: after && hash(after), previous: before && hash(before) };
  }
  const record = fields => Buffer.from(JSON.stringify({ schema, fingerprint: key, ...place.versions, ...fields }, null, 2) + '\n');
  const receipt = record({ files }), started = record({ pending: true, files: pending });
  // A copy is there before its file changes, and goes after its file is back.
  const work = [...copies.filter(({ after }) => after).map(copy => ({ ...copy, record: true })), ...plan, ...copies.filter(({ after }) => !after)];
  const done = same(receiptBytes, receipt) && work.every(({ before, after }) => same(before, after));
  publish(place.state, done ? work : [{ path: receiptPath, before: receiptBytes, after: started, record: true },
    ...work, { path: receiptPath, before: started, after: receipt }], () => {
    const result = checkInstall(target, recipe);
    if (!result.ok) throw Error(result.reason);
  });
  return { ...checkInstall(target, recipe), changed: plan.filter(({ before, after }) => !same(before, after)).map(({ path }) => path) };
}

/** Put every published file back and leave nothing of this package behind. */
export function uninstall(target) {
  const last = inspect(target), { place, receiptPath, receiptBytes, files } = last;
  // Without a receipt no package was changed. A killed installer can still
  // have left its lock or half a receipt.
  if (!receiptBytes) {
    if (!existsSync(place.state)) return { changed: [] };
    publish(place.state, [{ path: receiptPath, before: null, after: null }], () => {});
    try { rmdirSync(place.state); } catch { /* not empty */ }
    return { changed: [] };
  }
  const published = restore(last);
  const plan = files.map(({ file, path, now }) => ({ path, before: now, after: published.get(file) }));
  publish(place.state, [...plan, ...files.map(({ backup }) => ({ path: backup, before: read(backup), after: null })),
    { path: receiptPath, before: receiptBytes, after: null }], () => {});
  // Only folders that are empty now; anything else in there is not ours.
  for (const dir of new Set(files.flatMap(({ backup }) => {
    const parents = [];
    for (let at = dirname(backup); at.length >= place.state.length; at = dirname(at)) parents.push(at);
    return parents;
  }).sort((a, b) => b.length - a.length))) try { rmdirSync(dir); } catch { /* not empty, or gone */ }
  return { changed: plan.filter(({ before, after }) => !same(before, after)).map(({ path }) => path) };
}
