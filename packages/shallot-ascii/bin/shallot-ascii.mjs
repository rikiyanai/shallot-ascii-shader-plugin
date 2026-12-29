#!/usr/bin/env node
import { resolve } from 'node:path';
import { checkInstall, command as installCommand, install, uninstall } from '../installer/install.mjs';
import { refreshLater, updateNotice } from '../installer/updates.mjs';

const usage = `Usage: shallot-ascii <install|check|uninstall> [--target <project-dir>]
  install    Prepare the installed Shallot and typegpu for the renderer
  check      Verify every prepared file without changing any
  uninstall  Put the published files back`;

function main(args) {
  if (!args.length || args.includes('--help') || args.includes('-h')) return console.log(usage);
  const [command, flag, value] = args;
  if (!['install', 'check', 'uninstall'].includes(command) ||
      (args.length !== 1 && (args.length !== 3 || flag !== '--target' || !value || value.startsWith('-')))) {
    console.error(usage);
    process.exitCode = 2;
    return;
  }
  const target = resolve(value ?? '.'), say = text => console.log('[shallot-ascii] ' + text);
  if (command === 'uninstall') {
    const { changed } = uninstall(target);
    return say(changed.length ? changed.length + ' published files restored' : 'Nothing to restore');
  }
  let status = checkInstall(target);
  if (command === 'check') {
    if (!status.ok) throw Error(status.reason + '. Run ' + installCommand);
    say('Verified ' + status.receiptPath);
  } else if (status.ok) say('Already installed and verified');
  else {
    status = install(target);
    for (const file of status.changed) console.log('  ' + file);
    say(status.changed.length + ' files prepared. Receipt ' + status.receiptPath);
  }
  const notice = updateNotice(target, status.versions.shallot);
  if (notice) say(notice);
  refreshLater(target);
}

try {
  main(process.argv.slice(2));
} catch (error) {
  console.error('[shallot-ascii] ' + error.message);
  process.exitCode = 1;
}
