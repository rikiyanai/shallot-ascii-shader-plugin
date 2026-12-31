# MAIN for Shallot

[Try demo in the browser](https://rikiworld.com/SHALLOT-ASCII-SHADER/)

General purpose Structural / Line art style ASCII/Text Shader Plugin for the Shallot Game engine.

![City scene rendered as text in the browser](docs/browser-city.jpg)

The world, simulation, controls and cameras stay the game's own.

## Install

MAIN edits files inside the installed Shallot and TypeGPU packages. It accepts
Shallot 0.11.1 only, so pin that version, and the TypeGPU that Shallot brings.
With Bun it needs Bun 1.5.0. It is tested on Windows; macOS and Linux have not
been run.

The commands below take the `.tgz` file of a release, put next to the game's
own `package.json`. If you have the folder instead, run `npm pack` in it. That
writes the same kind of file.

npm:

```sh
npm install --save-exact ./shallot-ascii-main-0.2.0-alpha.5.tgz @dylanebert/shallot@0.11.1 vite@8
./node_modules/.bin/shallot-ascii install
```

Bun:

```sh
bun add --exact ./shallot-ascii-main-0.2.0-alpha.5.tgz @dylanebert/shallot@0.11.1 vite@8
./node_modules/.bin/shallot-ascii install
```

Call the command by this path. `npx` and `bunx` fetch a package of that name
from the registry when the local one is missing.

Keep the game's Shallot plugin in `vite.config.ts`:

```ts
import { shallot } from '@dylanebert/shallot/vite';
import { shallotAsciiVitePlugin } from '@shallot-ascii/main/vite';

export default { plugins: [shallot(), ...shallotAsciiVitePlugin()] };
```

If a page has Shallot's own startup card (`data-shallot-bootstrap`), a build with
this helper also keeps that card loading when a script that was added to the
page after the build, for example by the web host, cannot load. The game's own
failures still show. Pages without that card stay as they are.

Add the renderer to the game's plugins:

```ts
import { runApp } from '@dylanebert/shallot';
import { mainRenderer, selectableText } from '@shallot-ascii/main';

await runApp({ plugins: [Game, mainRenderer({ controls: false }), selectableText()] });
```

`mainRenderer()` alone draws the text on the canvas, as a picture: nobody can
select it. `selectableText()` shows the same page as text in the document, over
that canvas, in the bundled Saitamaar font.

## Check, update, undo

| Task | npm | Bun |
|---|---|---|
| Check the engine files | `./node_modules/.bin/shallot-ascii check` | same |
| After any reinstall, or a new MAIN version | `./node_modules/.bin/shallot-ascii install` | same |
| Restore the original engine | `./node_modules/.bin/shallot-ascii uninstall` | same |

`install` prints each changed file and keeps the published ones and a receipt in
`node_modules/.shallot-ascii`. If a check fails it puts everything back. A dev
server or build with the Vite helper stops when the engine files do not match.

To remove MAIN, run `uninstall` first, while the command is still there. Then
delete MAIN from the plugins and the Vite config, and remove the package.
Without `uninstall` the engine stays edited; `npm ci` or
`bun install --force` then restores it. A plain `bun install` does not.

Coming from a MAIN version for Shallot 0.10.5: that one kept no published
files. After changing the versions, delete the `node_modules` folder, install
the dependencies again, then run `install`. `bun install --force` is not
enough here: it leaves the old receipt, and `install` refuses.

About once a day the command and the dev server ask the npm registry for the
newest Shallot version and print a line if there is one. They never install
it. `SHALLOT_ASCII_NO_UPDATE_CHECK=1` or `CI` turns this off; for the dev
server also `shallotAsciiVitePlugin({ updates: false })`.

## Workspaces and other folders

The command and the Vite helper need the folder that holds the `node_modules`
with Shallot in it.

- **Workspace:** run the command at the workspace root and pass that root to
  the helper in each game:

  ```ts
  import { fileURLToPath } from 'node:url';
  const root = fileURLToPath(new URL('../..', import.meta.url));
  // plugins: [shallot(), ...shallotAsciiVitePlugin({ root })]
  ```

- **Bun workspace:** in Bun's default isolated layout the command fails at
  the root and in the game. Before installing, put this in the root
  `bunfig.toml`:

  ```toml
  [install]
  linker = "hoisted"
  ```

- **Vite `root` in a subfolder:** pass the project folder, for example
  `shallotAsciiVitePlugin({ root: '.' })`.
- All games that share one `node_modules` share the edited engine.

## In the game

`mainRenderer` options:

| Option | Default | Meaning |
|---|---|---|
| `ascii` | `true` | Start with text on |
| `rows` | automatic | Text rows on the page. `?rows=` in the address wins |
| `controls` | `true` | Add MAIN's own settings panel to the page |
| `ui` | none | Style that panel, for example `touchUiHooks()` from `@shallot-ascii/main/ui` |

Switch text on and off while the game runs:

```ts
import { MainRenderer } from '@shallot-ascii/main';

const view = world.resource(MainRenderer).controller; // undefined before the first frame
if (view) view.ascii = !view.ascii;
```

### Selecting text

The pointer plays the game until the game calls `select(true)`. Then the page
holds still and a person can select and copy it. The game itself goes on:
pause it, or ignore its input, in `onSelect`.

```ts
import { SelectableText } from '@shallot-ascii/main';

// In a plugin's initialize(world)
const text = world.resource(SelectableText);
const button = document.querySelector<HTMLButtonElement>('#select')!;
button.onclick = () => text.select(!text.selecting);
world.onDispose(text.onSelect((on) => { button.textContent = on ? 'Play' : 'Select text'; }));
```

| `SelectableText` | Meaning |
|---|---|
| `select(on)` | Let the pointer select, or play again. Does nothing while no text is shown |
| `enable(on)` | Text in the document (the default), or the same page on the canvas |
| `onSelect(changed)` | Calls `changed` now and at every change. Returns the function that ends it |
| `selecting`, `enabled`, `visible` | The state now |

`selectableText({ enabled: false })` starts on the canvas. `ink: (rgb) => string`
gives the CSS colour for a coloured character. No keys are added.

The text lies right after the canvas in the document, at `z-index: 0`. Give a
button or score that lies over the canvas a `position` and put it after the
canvas. Each World has its own text on its own canvas. With two full-size
canvases in one World, only the canvas of the active camera with the lowest
entity number gets selectable text. The other shows its text on the canvas.

### Resources

MAIN owns the main pass while it is installed, also with `ascii: false`. The
game's own `RenderPhases` drawing and its post-processing do not run. Give
MAIN the live data instead, from a plugin's `initialize(world)`:

| Resource | Use |
|---|---|
| `TextPoints` | `.source = () => GPUBuffer \| null`, one `vec4f` position per particle |
| `TextGauge` | `.pair = () => ({ bar, backing })`, the two sprites of a progress bar |
| `CameraLocators` | `.set(camera, entity)`, an `@` marker in a small view |
| `SurfacePaint` | `.set(mesh, [r, g, b])`, one colour for every use of a mesh |

`@shallot-ascii/main/assets` gives the URLs of the drawing font and its glyph
table. Every entry can be imported in `bun test`, without a browser.

## Native texture presenters

`mainRenderer({ offscreen: true, controls: false })` also exports text for cameras
bound with Shallot's `attachTexture`. A native host can read
`world.resource(MainRenderer).controller.displayText()` and present `nativeRows`
and their ink ranges. It owns input, timing, selection and its native UI.
This option is off by default; ordinary texture cameras continue through the
engine. Texture rebinding and disposal invalidate the old camera page.
The repository's separate Windows native host demonstrates this integration.

## Development

See [package maintenance](docs/development.md).

## License

See the [Shallot license](LICENSE-SHALLOT), [Box3D license](LICENSE-BOX3D) and [third party notices](THIRD-PARTY-NOTICES.md) for the terms that apply to bundled components.
