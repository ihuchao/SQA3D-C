# Synthetic room demo

Synthetic illustration; no model inference is run in the browser. The room and all its furniture are original procedural geometry, not a ScanNet or SQA3D sample. These point sets illustrate geometry, not QA scores. Real compound EM/EM-R: `NOT_EVALUATED`.

## Viewer contract

Fetch `scene.json` relative to the site's base path. `palette` holds sRGB hex strings. `original` and each entry of `presets` have `{id, label, track, count, xyz, colors}`. Compound `id` is the literal frozen setting ID. Render each frame independently: rows can disappear or be appended; do not interpolate by row index.

```js
const unpack = str => Uint8Array.from(atob(str), c => c.charCodeAt(0));
function decode(frame) {
  const bytes = unpack(frame.xyz);
  const view = new DataView(bytes.buffer);
  const positions = new Float32Array(3 * frame.count);
  for (let i = 0; i < positions.length; i++) {
    positions[i] = view.getInt16(2 * i, true) / 1000; // mm -> metres
  }
  return { positions, indices: unpack(frame.colors) }; // indices into scene.palette
}
```

World coordinates are Z-up, floor centred on (0, 0, 0), rear walls at -X and +Y. Set the orthographic camera's up before constructing controls. Look at `camera.target` from `target + 10 * direction`; `direction` points **toward the eye** (+X, -Y, +Z). Fit using `max(camera.height, camera.width / aspect)` as the vertical span (metres, including margin). Keep the original camera and scale when switching frames. For a Y-up viewer, map positions, direction and target with `(x,y,z) -> (x,z,-y)`. Convert palette entries via `new THREE.Color(hex)` for linear vertex colors. Use small round, opaque points with depth testing on charcoal (`background`); color and face shading are baked in.

At the supplied fit, try a round point **diameter** of 3.35 CSS px on a 540 x 440 canvas and 2 CSS px on a 300 x 245 canvas. Scale with projected metres, not with the number of retained points: increasing diameter after sparsification disguises the loss. Base swatches: lavender upholstery `#b79bff`, coral armchair `#ff8777`, yellow lamp/table `#ffda63`, mint foliage `#72e8bc`, charcoal `#232529`. Palette index 0 highlights generated ghost rows in peach; it is a display convention, not an observed RGB value.

## Frames

| Track | ID | Points | Interpretation |
| --- | --- | ---: | --- |
| Clean | `original` | 9,352 | The same authored cutaway is the input to every preset. |
| V1 | `density_sparsification__moderate` | 2,338 | Historical row-order RNG; retain 25%. |
| V2 | `c2__den1-jit3__o-den-jit` | 4,676 | Retain 50%, then jitter with 5 cm standard deviation. |
| V3 | `c2__res3-jit2__o-res-jit` | 9,352 | Snap to a 10 cm grid, then add 3 cm jitter. |
| V3 | `c2__res3-jit2__o-jit-res` | 9,352 | Same per-ID jitter, then snap to the grid. Coincident points are not deduplicated. |
| V4 | `c5__den1-res2-jit3-gho1-crp2__o-den-res-jit-gho-crp` | 1,263 | All five families in canonical order. The final crop retains 35 ghost rows. |

The track is a display grouping, not a separate seed. Each compound frame records the frozen members, execution order, configuration hash and pre-encoding array digest. The scene ID is `synthetic_atelier`, the compound master seed is `20260628`, and the replicate is `0`. The V1 seed is stored as a decimal string to avoid losing 64-bit precision in JavaScript. Do not use the historical V1 frame as a matched singleton control for a compound setting.

## Offline generation

From the repository root, with NumPy installed (tested: CPython 3.12.4, NumPy 1.26.4, Windows):

```sh
python -B tools/generate_scene.py --compound-only --check
```

This regenerates the original and all four compound frames, compares them to the committed asset, and explicitly excludes V1. To write these frames separately, use `--compound-only --output room-compound.json` instead. The default engine is the local `sqa3dc_compound/` package. Its resources are `sqa3dc_compound/registry/`, `sqa3dc_compound/pins.json` and `sqa3dc_compound/synthetic_fixture/`; this generator needs only the package code and registry. It validates the registry, constructs a clean state with identity alignment, and calls `composition.compose` for each compound ID. It does not read the RC's toy fixture or any real scene. No network, model, scorer, or GPU is involved.

To rebuild **all** frames, provide a trusted, separately obtained historical V1 tree. Replace the example path with your local directory:

```sh
python -B tools/generate_scene.py --v1-root /path/to/historical-v1 --check
python -B tools/generate_scene.py --v1-root /path/to/historical-v1
```

The first command compares exact bytes without writing; the second writes `website/public/scene.json`. The script checks SHA-256 pins for `operators/pointcloud_c_ops_step08.py`, `benchmark.py` and `metadata/config.json` before loading the external seed and operator functions. The operator pin also matches the RC registry's recorded source. Missing or mismatched files fail the full build; there is no V1 approximation or bundled historical source. The website serves the committed JSON without requiring these files.

The room is sampled procedurally and snapped to millimetres **before** creating the clean state. After each operator pipeline, export rounds coordinates to the nearest millimetre (at most 0.5 mm per axis) for display; it never subsamples or recentres a degraded frame. Use the engine outputs, not the display encoding, for diagnostics.

Generated with the Phase 5 RC (archive SHA-256 `df56e4de8d488fed47c158a980c4de725e9d5ebc2e23512ddf1c315e6878b11c`, selected with `--engine-root` pointing to its source tree); byte-identical regeneration verified with the relocated package on the same machine. Asset: 343,051 bytes, SHA-256 `25bb33efc4a432d85bc41f4ddcb74b04f7b05ca62d26b14677cd931615966ee5`. This is not cross-platform replay evidence (`R5_UNVERIFIED`).
