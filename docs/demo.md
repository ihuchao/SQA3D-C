# Synthetic Scene Explorer

[Open the explorer](https://ihuchao.github.io/SQA3D-C/#demo). Each scene has 97 selectable static previews plus Clean. Several tracks compare the **same** configuration; their entries share a physical frame rather than another draw. All geometry is original synthetic data. No online generation or model inference. Real V2–V4 EM/EM-R: **NOT_EVALUATED**.

| Track | Previews per scene | Full catalog | Selection rule |
|---|---:|---:|---|
| V1 | 15 | 15 | Every historical family at Mild, Moderate and Severe |
| V2 | 36 | 90 | All ten pairs at each of three uniform levels, plus all six mixed Density/Jitter assignments |
| V3 | 20 | 180 | All ten Moderate pairs in both execution orders |
| V4 | 26 | 1,008 | All Moderate combinations: 10 pairs, 10 triples, 5 quadruples, 1 quintuple |

Atelier (9,352 Clean points), Office (8,472), and Corridor (5,858) each have **78 physical frames**: one Clean, 15 V1, 36 V2, 10 extra reverse V3 and 16 extra higher-order V4. This is 234 frames and one index, not 234 independent benchmark settings. The V3 forward and V4 two-family Moderate entries share the corresponding V2 URL, SHA-256 and underlying array digest. A catalog-only selection never borrows another setting's geometry or diagnostics. The copyable CLI operates on a separately prepared input, not on the rendered web frame.

## Provenance and diagnostics

The [index](../website/public/demo/index.json) has schema `sqa3dc.explorer.v3`. Its catalog enumerates the full frozen Compound setting IDs by track. Each scene maps `frames_by_id` to assets and stores track-specific `preview_ids_by_track` and ten `order_pairs`. Pair records identify **both** setting IDs. Frame records contain the raw logical digest, source Clean digest, configuration hash, protocol, seed, replicate, members, order, metrics, URL relative to the index and encoded-file SHA. Per-ID fields for Compound and the original row-order generator for V1 are different protocols, not interchangeable singleton controls.

V1 executes the checksum-pinned historical dispatch, seed, parameters, aligned-coordinate transformation and superpoint writer on the three authored scenes. Retained indices identify Density/Crop survivors. Resolution and Jitter preserve row correspondence; Ghost appends explicitly masked rows. Appended ghost IDs are diagnostic labels, not inputs to V1 randomness. The historical source and real data are not redistributed. The original Atelier Clean and Moderate Density frame bytes are preserved.

Diagnostics use the full pre-display arrays and [Phase 4 geometry code](../sqa3dc_compound/evaluation/geometry.py). Original retention is the proportion of Clean IDs retained; Ghost fraction uses the final point count as denominator. Survivor mean/P95 are distances between matched originals, in metres in the index and centimetres in the UI. Coverage is the fraction of occupied Clean voxels matched by surviving originals on 5 cm / 10 cm grids. Null is N/A. V3 shows matched-ID counts and Jaccard, mean/max position shift and ghost counts for the selected pair. A zero order difference is valid.

The browser requests the index, the selected original and selected degraded frame. It checks the payload SHA and ID before display. Decode `xyz` as base64 little-endian int16 millimetres, `colors` and `origin` as uint8; origin 1 denotes an appended ghost. Ghost highlighting changes its color, not its visibility. The two orthographic views share orbit, target, zoom and point scale. WebGL-unavailable browsers can render the same payload as a labeled 2D projection.

## Rebuilding the gallery

From the repository root, install the package and use an independently authorized historical source tree containing the four files pinned by [the historical adapter](../tools/explorer_historical.py). These are source and configuration dependencies, not scan/QA downloads. A full V1 rebuild without the pinned sources is unsupported; serving and testing the distributed static assets does not require them.

```sh
python -m pip install .
python -B tools/generate_explorer.py --v1-root /path/to/historical-v1 --write --audit ../private-explorer-build
python -B tools/generate_explorer.py --v1-root /path/to/historical-v1 --check --audit ../private-explorer-check
python -IB -m unittest discover -s tests -v
```

Use a **new**, private audit directory for each invocation. Two separate cold producers construct the full set at replicate 0, compare every logical field (R2), canonical array digest (R3), index and display payload bytes, and verify the size budgets before installation. The index is the commit point: readers never select a new frame before its payload is in place. Clean geometry is authored at millimetre resolution; degraded geometry is rounded only for the display codec. Same-environment replay does not establish cross-platform R5 (`R5_UNVERIFIED`).

To build the static site, run `npm ci`, `npm run lint`, `npm run typecheck` and `npm run build` from `website/`. Neither the site build nor the public CLI tests download restricted assets. The immutable, earlier single-room archive has a different schema and a smaller historical preset selection:

## Legacy room (v1 schema)

Synthetic illustration; no model inference is run in the browser. The room and all its furniture are original procedural geometry, not a ScanNet or SQA3D sample. These point sets illustrate geometry, not QA scores. Real compound EM/EM-R: `NOT_EVALUATED`.

### Legacy viewer contract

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

### Legacy frames

| Track | ID | Points | Interpretation |
| --- | --- | ---: | --- |
| Clean | `original` | 9,352 | The same authored cutaway is the input to every preset. |
| V1 | `density_sparsification__moderate` | 2,338 | Historical row-order RNG; retain 25%. |
| V2 | `c2__den1-jit3__o-den-jit` | 4,676 | Retain 50%, then jitter with 5 cm standard deviation. |
| V3 | `c2__res3-jit2__o-res-jit` | 9,352 | Snap to a 10 cm grid, then add 3 cm jitter. |
| V3 | `c2__res3-jit2__o-jit-res` | 9,352 | Same per-ID jitter, then snap to the grid. Coincident points are not deduplicated. |
| V4 | `c5__den1-res2-jit3-gho1-crp2__o-den-res-jit-gho-crp` | 1,263 | All five families in canonical order. The final crop retains 35 ghost rows. |

The track is a display grouping, not a separate seed. Each compound frame records the frozen members, execution order, configuration hash and pre-encoding array digest. The scene ID is `synthetic_atelier`, the compound master seed is `20260628`, and the replicate is `0`. The V1 seed is stored as a decimal string to avoid losing 64-bit precision in JavaScript. Do not use the historical V1 frame as a matched singleton control for a compound setting.

### Legacy offline generation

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
