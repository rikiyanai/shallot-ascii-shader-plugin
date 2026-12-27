/** Engine patches are pure text functions. They run on copies of the published
 * files and never read or write a package themselves; the installer does that.
 *
 * A patch is `{files, adds}`. Both are keyed by path under node_modules. An
 * entry of `files` turns the current text of that file into the next one, and
 * an entry of `adds` is the text of a file the package does not have. */
export const engine = '@dylanebert/shallot/src/';
export const gpu = 'typegpu/';

/** Replace one exact piece of source. A package whose text differs fails here,
 * by name, before the installer has written anything. */
export function once(source, from, to, what) {
  const at = source.indexOf(from);
  if (at < 0 || source.indexOf(from, at + 1) >= 0) throw Error('Unsupported package source: ' + what);
  return source.slice(0, at) + to + source.slice(at + from.length);
}
/** Insert before or after a piece of source that must be there exactly once. */
export const after = (source, anchor, text, what) => once(source, anchor, anchor + text, what);
export const before = (source, anchor, text, what) => once(source, anchor, text + anchor, what);
export const append = (source, text) => source.trimEnd() + '\n\n' + text.trim() + '\n';

/** Run patches in order over `read(path)`, which returns the published text or
 * undefined. Returns every changed file, and which of them are new. */
export function applyPatches(patches, read) {
  const files = new Map();
  for (const patch of patches) {
    for (const [path, edit] of Object.entries(patch.files ?? {})) {
      const text = files.get(path)?.text ?? read(path);
      if (text === undefined) throw Error('Unsupported package source: ' + path + ' is missing');
      files.set(path, { text: edit(text), added: files.get(path)?.added ?? false });
    }
    for (const [path, text] of Object.entries(patch.adds ?? {})) {
      if (files.has(path) || read(path) !== undefined) throw Error('Unsupported package source: ' + path + ' already exists');
      files.set(path, { text, added: true });
    }
  }
  return files;
}
