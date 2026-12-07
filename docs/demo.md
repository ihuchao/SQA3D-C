# Synthetic Scene Explorer

The explorer loads `demo/index.json` relative to the site's base URL. The old
`scene.json` remains immutable; its single-room contract is documented below.
All three scenes are original project-authored geometry. No scanned data,
model inference, or real compound scores are included (`NOT_EVALUATED`).

## Explorer v2 contract

- Index: `{schema:"sqa3dc.explorer.v2", background, palette, scenes:[...]}`.
- Scene: `{scene_id,label,provenance,clean_seed,camera,frames,order_comparison}`.
  Provenance is descriptive text; camera has `target,direction,up,width,height`.
- Frame descriptor: `{id,label,track,url,count,ghost_count,members,execution_order,protocol_id,seed,replicate,source_clean_digest,config_sha256,output_array_digest,geometry_metrics,provenance,sha256}`.
  Clean has ID `original`; tracks are `Clean`, `V1` (atelier only), `V2`,
  `V3`, `V4`. Members have `family,level,parameter,value`. Clean has no
  setting; its configuration hash is null. Historical seeds are decimal strings.
- Fetch a descriptor's URL **relative to the index URL**, not the HTML page.
  Payload: `{id,count,xyz,colors,origin}`. All three arrays are base64 strings.
  Decode XYZ as interleaved little-endian int16 millimetres, colors as uint8
  palette indices and **origin as uint8 (1 = ghost, 0 = original)**. Palette
  slot 0 is a display-only ghost highlight; unhighlighted ghosts can be gray.
- World units are metres, Z-up. Look at target from the direction **toward the
  eye**. Use the scene camera for both panes; orthographic vertical span is
  `max(camera.height,camera.width/aspect)`. Synchronize pose and zoom, and
  scale point diameter with projected metres, never with the frame point count.
- Phase 4 `geometry_metrics`: counts `n_clean,n_final,n_original_final,n_ghost_final`;
  ratios `original_point_retention,ghost_fraction_final,coverage_3d_h005m,coverage_3d_h010m`;
  survivor displacements `displacement_mean_m,displacement_p95_m`. Multiply
  ratios by 100 for percent and metres by 100 for centimetres. Null means N/A.
  Coverage uses occupied clean voxels, the clean minimum as origin, and ignores ghosts.
- Scene `order_comparison` compares its two V3 outputs: `canonical,reverse,
  n_shared_original,n_union_original,original_id_jaccard,order_xyz_mean_m,
  order_xyz_max_m,ghost_count_AB,ghost_count_BA`. Distances are matched on
  shared original stable IDs; do not pair rows by position.

## Verified scene and preset inventory

The [public index](../website/public/demo/index.json) lists every shipped frame,
including its exact setting ID, config hash, logical digest, encoded-file SHA-256,
seed, track, source and diagnostics. The scene source revision is
`explorer-v2.1` ([generator](../tools/generate_explorer.py)).

| Scene | Original layout | Clean points | Ghost/Crop survivors (original + ghost) | Mean V3 order distance |
| --- | --- | ---: | ---: | ---: |
| Atelier | Original furnished cutaway, seed 217 | 9,352 | 5,302 + 671 | 5.97 cm |
| Office | Three workstations, monitors, chairs, binder shelf; seed 403 | 8,472 | 4,233 + 683 | 6.02 cm |
| Corridor | L-shaped passage, open bays, lintels, bench; seed 719 | 5,858 | 3,059 + 479 | 6.27 cm |

Ghost/Crop here is the additional V2 setting `c2__gho3-crp1__o-gho-crp`;
its `crop` object records input and output original and ghost counts at that
stage. The separate V4 example applies all five families. The paired V3
settings share all original IDs in these scenes (Jaccard 1.0) but changing
the order changes their coordinates. This is geometry, not an accuracy score.

## Building the explorer

From the repository root with the package dependencies installed:

```sh
python -B tools/generate_explorer.py --write
python -B tools/generate_explorer.py --check
python -IB -m unittest discover -s tests -p test_explorer_assets.py -v
```

Both generation modes construct each scene twice and compare all logical fields,
stable IDs, stage records (R2), canonical array digests (R3) and export bytes
within the current environment. `--check` additionally compares the result
with the archive on disk. The distributed Windows snapshot (Python 3.12.4,
NumPy 1.26.4) has 19 frames plus an index, totaling 509,322 bytes gzipped
file by file. CI checks the shipped checksums, camera bounds, masks, registry,
metrics, decoded geometry, and repeatability on its own host. It does not
require every OS to reproduce the Windows JSON byte stream. `R5_UNVERIFIED`.

The offline builder calls the frozen [Phase 4 diagnostics](../sqa3dc_compound/evaluation/geometry.py)
on aligned, **pre-display** engine output. The V3 comparison maps the engine's
flat stage bounding boxes into Phase 4's audit record shape without changing
their values. Original-authored Clean coordinates are snapped to millimetres
before identity assignment; degraded outputs are rounded only for display.

The former atelier archive is byte-pinned. V1 imports its original encoded
density rows: no new historical samples, no private producer at runtime, no
compound singleton substitute. Density only selected original rows, so the
unique authored Clean millimetre triples identify their exact pre-display
coordinates and original attributes. The seed, producer/config pins and V1
parameters come from the historical artifact or its verified producer metadata.
Its new logical digest identifies this reconstructed lineage state, not an
unavailable historical serialized file. There is no V1 preset for the other rooms.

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
