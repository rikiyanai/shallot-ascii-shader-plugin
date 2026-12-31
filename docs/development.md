# Package maintenance

Run commands from the repository root.

The public folder holds the finished JavaScript, with its types and assets.
After a change in it, raise `version` in its `package.json` and run `npm pack`
there. npm and Bun keep the installed copy when the version is the same, without
a message.
