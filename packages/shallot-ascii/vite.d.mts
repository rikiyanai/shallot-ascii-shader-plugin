import type { Plugin } from 'vite';
/** The Shallot release that this version of the renderer is written for. */
export declare const SUPPORTED_SHALLOT_VERSION: string;
export declare function verifyInstalledEngineSeam(root?: string):
  { ok: true; fingerprint: string; receiptPath: string; versions: { shallot: string; typegpu: string } } |
  { ok: false; reason: string };
export declare function shallotAsciiVitePlugin(options?: {
  root?: string;
  verifySeam?: boolean;
  /** Say when a newer Shallot is released. It never installs one. */
  updates?: boolean;
}): Plugin[];
