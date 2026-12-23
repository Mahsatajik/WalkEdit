# Interactive motion viewer

Run the [local app](../README.md#chat-workspace) in a browser with WebGL 2.
Without a default source or saved session, the viewer opens a read-only
ACCAD example. Use **3D skeleton** after rendering your own edit to inspect
the actual joint tracks. **Video** switches back to the mesh comparison.
For a revision created before this feature, send a timing command to render
a new revision.

- Drag to orbit, scroll or pinch to zoom, and use **Reset view** to reframe.
- **Follow** centers each pelvis horizontally. Clear it to compare world
  positions with identical framing. The ground grid is a visual reference.
- Play, pause, scrub, step by one frame, change preview rate or toggle loop.
  Playback rate affects both panels and leaves exported motion unchanged.
- Both clips start at frame zero. The shorter one freezes at its final frame.
  The slider ends at the longer track's last sample. The MP4 has an additional
  0.4 second hold. The video and 3D players have independent playheads.

## Data

The SMPL-X worker captures the first 22 world-space joints during vertex
generation. The reference and edit use the same 30 Hz output clock. Each
successful render publishes a session-scoped `joints.json` with `fps`,
`parents` (root −1), `head` (joint index), `original` and `edited`.
Positions use Y up, in meters, rounded to four decimals and indexed by
frame, joint and XYZ coordinate. The file contains motion data. Keep it
private alongside the other session artifacts. The browser receives no
model weights. Older renderers can omit the viewer flag and keep video playback.

## Rebuild optional assets

Three.js and OrbitControls are bundled locally. Serving the app needs no npm
installation and makes no CDN requests. From the repository root on Linux:

```sh
npm install --prefix /tmp/we-three three@0.180.0 esbuild@0.25.12
NODE_PATH=/tmp/we-three/node_modules /tmp/we-three/node_modules/.bin/esbuild scripts/viewer-deps.js --bundle --minify --format=esm --outfile=web/vendor/three.js
sed -i 's/[[:blank:]]*$//' web/vendor/three.js
cp /tmp/we-three/node_modules/three/LICENSE web/vendor/three.LICENSE.txt
```

With the base Python dependencies and the ACCAD quick-walk ZIP from
`scripts/demo.py` in `data/`, run `python -m scripts.viewer_demo`.
The example uses a four-second excerpt beginning at two seconds, centered
on the initial horizontal root position and resampled at 1× and 1.5×.
See [third-party credits](../THIRD_PARTY.md).
