# Implementation guide: the terrain path pipeline

The coding reference. Read the section for a module here before changing it, and update that section in the same piece of work when behaviour, function signatures or config keys change. [progress.md](progress.md) holds the goals, decisions and findings; this file says what each module does and how it should behave. It describes interfaces and behaviour only. Where a value is not final it is a config key with a provisional default, so nothing here waits on an open question.

## 0. Current pipeline and status

The project is a one-way pipeline ([progress.md](progress.md), revision 6): a real place becomes a classified height map with the kart's traversability rules, a VLM gives one cost map per site, weighted A* plans routes, and a diffusion model is trained once on them. The refinement loop of earlier revisions is dropped. Sections 7.4 to 7.9 were written for the loop; the table says what still applies.

| Part | Status |
| --- | --- |
| Sections 2 to 5: ground rules, layout, conventions, generator files | Apply. In section 4, "Rounds" now means one round (round 0) |
| 7.1 to 7.3: config, site loading, alignment | Apply. The colour grid is still written, for people to look at; it is no model input |
| 7.4 `geometry.py` | Replaced by `terrain.py` (7.13). The planner still reads its masks until it is switched over |
| 7.5 `belief.py`, and the belief provider in 7.6 | Off the path. The VLM gives one cost function per site, evaluated on the cells (7.18); `FileSemantics` loads it |
| 7.7 to 7.8 `fusion.py`, `expert.py` | Apply, with one round only. To do: plan on `obstacle.npy` and `field.npy` in place of the blocked masks, and 100 queries per site in place of queries per tile |
| 7.9 `dataset.py` | To change: a sample holds ground height, labels and the obstacle map; the colour tile goes |
| 7.10 to 7.12: metrics, previews, runner | Apply. The runner has two optional stages (7.13, 7.14) |
| 7.13 to 7.18: `terrain.py`, `view3d.py`, DEM sites, `scan.py`, places and gallery, `vlm.py` | Current. These are the active modules |
| Sections 8 and 9: build order, tests | Build order is the record of the loop-era build; steps for `terrain`, `scan`, `view3d`, `vlm` are tested in `tests/test_terrain.py`, `test_scan.py`, `test_view3d.py`, `test_vlm.py` |
| Section 10, "Left for later" | Rewritten for the current plan |

## 1. Scope

The pipeline, in the order the modules run:

1. Elevation data in: a generator folder (`site.py`) or a USGS 1 m raster (`scripts/fetch_3dep.py`, 7.15).
2. Scaling and one grid (`align.py`, 7.3).
3. The classified height map and obstacle map by the kart's rules (`terrain.py`, 7.13).
4. Scanning a large place for map-sized windows, and a gallery and 3D pages to choose sites by eye (`scan.py`, `gallery.py`, `view3d.py`, 7.14 to 7.17).
5. A VLM cost function per chosen site (`vlm.py`, 7.18).
6. Queries, weighted A* and smoothing (`expert.py`, 7.8), then the dataset (`dataset.py`, 7.9).

This guide covers every part that involves no trained model. The diffusion model and its training are not built here.

| Built | Not built yet |
| --- | --- |
| Config loading, site loading, alignment | Choosing the 10 sites (by eye from the gallery) |
| Classified height map, scan, 3D views, gallery | Planner and dataset switched to the new maps |
| VLM image rendering and reply ingestion (`vlm.py`) | The diffusion model and training code |
| Query sampling, weighted A*, smoothing, dataset index and loader (on the old inputs) | Gazebo evaluation |
| Path metrics, previews, pipeline runner, tests | Anything for the real kart |

The loop-era modules (`geometry.py`, `belief.py`, the belief provider) stay in the code and tests as they are, off the path. With the `zero` provider the pipeline runs end to end on geometry alone, which is still one of the baselines.

## 2. Ground rules

- Python 3.11 or later, managed with `uv`. Allowed dependencies: numpy, scipy, scikit-image, Pillow, PyYAML, matplotlib, pytest. No PyTorch in these stages. Ask before adding anything else.
- No network access from the pipeline. No API keys anywhere in the code: `scripts/run_vlm.py` reads one from the environment or the git-ignored `.env`.
- Never write inside `sites/`. All outputs go under `data/`.
- Every tunable number comes from the config. No constants buried in functions.
- Every stage is a pure function of its input files and the config. Same inputs and seed give byte-identical outputs.
- Functions that do the maths take and return arrays. File reading and writing lives in thin wrapper functions, so the maths can be tested without files.
- If something needed is missing from this guide, add a config key with a default, and list it in your final report. Do not guess silently.
- Final report: what was built, test results, every assumption made, every provisional value you relied on.

## 3. Repository layout

```
terrain/
  progress.md
  implementation.md
  ASSUMPTIONS.md
  TERRAIN_DATA.md
  pyproject.toml
  configs/
    default.yaml          all keys from section 6
    dev_joshimath.yaml    overrides for the sample site (loop era)
    kart.yaml             the kart's 0.05 m grid
    kart_joshimath.yaml   kart grid on the Joshimath sample
    kart_tenth.yaml       kart grid at the 1/10 scale, used by the scan
  sites/                   downloaded inputs, one folder per site, read-only, not in git
  data/                    pipeline outputs, not in git
  scripts/
    fetch_3dep.py          network use, with build_places.py and run_vlm.py (7.15)
    build_places.py        many places at once (7.17)
    make_terrain_figures.py
    run_vlm.py             the VLM call through the OpenAI API (7.18)
    run_vlm_batch.py       run_vlm.py on 3 to 4 windows per place, then the gallery (7.18)
    dry_run_scores.py, dry_run_check.py   two-round dry run (loop era)
  terrainpath/
    config.py  site.py  align.py             7.1 to 7.3
    terrain.py  view3d.py                    7.13, 7.14
    scan.py  gallery.py                      7.16, 7.17
    vlm.py                                   7.18
    expert.py  dataset.py  metrics.py        7.8 to 7.10
    viz.py  run_pipeline.py                  7.11, 7.12
    geometry.py  belief.py  semantics.py  fusion.py   loop era, off the path
  tests/
    conftest.py            synthetic site fixtures
    test_<module>.py       one per module
```

## 4. Conventions

**Grid.** All rasters for a site share one grid. Arrays are indexed `[row, col]`. Row 0 is the north edge, column 0 is the west edge.

**Site frame.** Positions are `(x, y)` in metres in the scaled world: `x` runs east along columns, `y` runs south along rows, origin at the north-west corner. A cell's centre is at `x = (col + 0.5) * cell_size`, `y = (row + 0.5) * cell_size`. Conversion to Gazebo's frame is a later concern and is not done here.

**Tile frame.** Inside a tile, positions are `(u, v)` in the range -1 to 1: `u` along columns, `v` along rows, with -1 and 1 at the tile's outer edges. Model-facing data uses this frame.

**Units.** Metres, degrees for slope, costs unitless. "Scaled" always means after the scale factors are applied; all pipeline outputs are scaled.

**Types.** Heights and costs are float32. Masks are bool. Colour is uint8 with shape `[rows, cols, 3]`, RGB order. Blocked cells in a cost map hold `inf`.

**Files.** Each raster is its own `.npy` file so it can be memory-mapped. Records are JSON Lines, one object per line. Each stage also writes `<stage>.meta.json` with the config values it used, its input file names and a hash of the config.

**Randomness.** One global `seed` in the config. Each unit of work gets its own generator derived from the seed, the site name, the tile id and a stage name. Use a stable hash for the strings (for example CRC32), not Python's built-in `hash`, which changes between runs.

**Reruns.** A stage skips its work when its outputs exist and its recorded config hash matches. A `--force` flag overrides.

**Rounds.** The loop runs in numbered rounds starting at 0. Maps, geometry, tiles and queries are computed once per site and never change. The cost belief grows by appending. The semantic cost, the routes and the dataset index are computed per round and written under `data/<site>/round_<n>/`, so any round can be inspected or rebuilt later.

## 5. What the generator's files look like

These facts were checked against the generator's source and its two sample worlds on 13 Nov 2026. The loader must handle all of them.

| Fact | Consequence for the loader |
| --- | --- |
| The terrain extent is in the world file: the first `<heightmap>` element's `<size>` holds three numbers, east-west metres, north-south metres, and height range in metres | Parse it from `*.world`, or from `model.sdf` when present |
| `height_map.png` is 16-bit grayscale (8-bit for Fortress), always square, with side 257, 513, 1025, 2049 or 4097 | Read the bit depth from the file; do not assume |
| The height map is *stretched* to that square from the site's bounding box | Its pixels are not square on the ground. Use the east-west and north-south extents separately |
| Pixel values run from about 0 at the lowest point to about the bit-depth maximum (65535 or 255) at the highest. Not exactly: Joshimath runs 11 to 65491 | Height in metres = pixel value / bit-depth maximum x height range. Never divide by the image's own largest value |
| The elevation source is about 30 m per sample, then blurred | The height map is smooth. Interpolate it smoothly (cubic), never nearest |
| `aerial.png` has uniform ground scale. A non-square site is *padded* to a square with gray (128, 128, 128) on the bottom or right | Ground metres per pixel = larger extent / image side. Only the top-left region is real |
| Ground outside the drawn polygon is painted the same gray | Build a validity mask from it |
| Row 0 of both images is north | Matches the grid convention |
| Buildings, if enabled, are a separate mesh file | Ignore `buildings.dae`. Sites for this project are generated with buildings off |

Sample sites for development are in the generator's repository under `sample_worlds/`: `Joshimath` (mountains, about 15.4 km by 11.4 km, 2049-pixel height map, 7474-pixel aerial image) and `applepark` (flat, urban). Copy them into `sites/`. Images this large may exceed Pillow's default size guard; raise it deliberately in the loader.

## 6. Configuration

One YAML file, loaded into typed, immutable objects. Unknown keys are an error. Values marked provisional are placeholders the project will tune; build so that changing them needs no code change.

| Key | Default | Meaning |
| --- | --- | --- |
| `seed` | 0 | Global seed |
| `site.crop_m` | null | Optional window `[x0, y0, x1, y1]` in unscaled site metres, to work on part of a site |
| `scale.xy` | 0.25 (agreed starting value) | Horizontal scale factor applied to the real terrain |
| `scale.z` | 0.25 (agreed starting value) | Vertical scale factor. Equal to `scale.xy` keeps slopes unchanged |
| `grid.cell_size_m` | 0.2 (provisional) | Cell size in the scaled world |
| `grid.max_cells_per_side` | 8192 | Refuse to build a larger grid; the error says how to fix it (crop or smaller scale) |
| `grid.height_smooth_sigma_cells` | 0 | Optional extra Gaussian smoothing of the height grid |
| `kart.width_m`, `kart.length_m` | 0.4, 0.7 | Kart footprint |
| `kart.max_slope_deg` | 20 (provisional) | Steeper cells are blocked |
| `kart.max_step_m` | 0.08 (provisional) | Larger height changes per cell length are blocked. Keep it above tan(`kart.max_slope_deg`) x `grid.cell_size_m` (0.073 at the defaults), or it becomes the real slope limit |
| `kart.inflate_radius_m` | 0.4 (provisional) | Blocked cells grow by this radius, the circle containing the kart |
| `terrain.robot_width_m` | 0.43 (the lab stack's `robot.width`) | The robot's centre fits where the obstacle field is at least half of this |
| `terrain.max_step_m` | 0.06 (`sensor.max_step`) | A height change the robot cannot drive over |
| `terrain.max_slope_rad` | 0.35 (`sensor.max_slope`, 20 degrees) | The steepest ground it drives on |
| `terrain.ground_window_m` | 0.333 (`ground_window`) | Radius of the ground median and of the slope plane |
| `terrain.step_cells` | 2 (`STEP_CELLS`) | The step rule compares cells up to this many apart, so it assumes 0.05 m cells |
| `terrain.field_cap_m` | 2.5 (`max_distance`) | Largest value of the obstacle field |
| `terrain.block_rows` | 256 | Rows worked per block, to bound memory; does not change results |
| `scan.window_cells`, `scan.stride_cells` | 640, 160 (provisional) | Side of a candidate map and the step between candidates; the stride must divide the side |
| `scan.tile_cells`, `scan.workers` | 1280, 3 | The site is classified in tiles of this side, this many at once |
| `scan.free_share_min`, `scan.free_share_max` | 0.7, 1.0 (provisional) | An obstacle map has the share where the kart's centre fits between these |
| `scan.min_connected_share` | 0.9 (provisional) | Both kinds: this share of the free ground is one region |
| `scan.max_unknown_share` | 0 | Both kinds: no more unknown ground than this |
| `scan.max_patch_share` | 0.15 (provisional) | An obstacle map's largest single obstacle patch, as a share of the window |
| `scan.max_detour_p90` | 1.6 (provisional) | An obstacle map's 90th percentile detour (route length over straight length) |
| `scan.bend_detour` | 1.1 | Obstacle maps are ranked by the share of routes with a detour above this |
| `scan.n_pairs`, `scan.n_sources`, `scan.min_separation_frac` | 320, 16, 0.4 | Random start and goal pairs tried per window, the starts they come from, and their least distance as a fraction of the window |
| `scan.top_k` | 6 | Obstacle maps picked per site |
| `scan.open_obstacle_max`, `scan.open_min_hill_m` | 0.02, 1.5 (provisional) | An open map has at most this obstacle share and at least this hill (m, kart scale) |
| `scan.open_top_k` | 2 | Open maps picked per site, after the obstacle maps |
| `scan.preview_stride` | 8 | Cells per pixel of the overview image |
| `geometry.slope_power` | 2 | Shape of the slope cost curve |
| `semantics.provider` | `belief` | `belief`, `zero` or `file` |
| `semantics.file_path` | null | Raster to load when the provider is `file` |
| `belief.patch_cells` | 16 (provisional) | Side of a scored patch, in grid cells |
| `belief.prior_score` | 0.5 (provisional) | Danger assumed for a patch with no scores |
| `belief.prior_weight` | 1 (provisional) | How many scores the prior counts as |
| `belief.n_resamples` | 3000 | Bayesian bootstrap draws |
| `belief.alpha` | 0.1 | Risk level; 0 gives the mean, values near 1 are very cautious |
| `belief.soft_edge_cells` | 0 | Optional blur that spreads a patch's cost into its neighbours |
| `fusion.presets` | cautious (10, 10), balanced (4, 4), direct (1, 1), all provisional | Named pairs of geometry weight and semantic weight |
| `tiles.size_cells`, `tiles.stride_cells` | 512, 256 (provisional) | Tile size and spacing |
| `expert.queries_per_tile` | 40 (provisional) | Queries kept per tile |
| `expert.candidate_factor` | 2 | Candidates sampled per kept query, for balancing |
| `expert.min_separation_frac` | 0.4 (provisional) | Minimum start-goal distance as a fraction of tile side |
| `expert.max_straight_share` | 0.4 (provisional) | Largest share of near-straight routes kept |
| `expert.detour_bins` | 1.05, 1.2, 1.5 | Edges for grouping routes by detour ratio |
| `expert.keepout.query_share` | 0.3 (provisional) | Share of queries that get random forbidden zones |
| `expert.keepout.max_zones`, `expert.keepout.size_m` | 3, [2, 10] (provisional) | Count and side-length range of zones |
| `expert.smooth.shortcut_tol` | 0.02 | A shortcut may cost this much more than the piece it replaces |
| `expert.smooth.cost_margin` | 0.05 | A smoothed route may cost this much more than the raw route |
| `expert.smooth.strengths` | a decreasing list | Smoothing strengths to try, strongest first |
| `expert.dedupe_dist_m` | 0.5 (provisional) | Routes closer than this on average count as one |
| `dataset.n_waypoints` | 64 | Points per route |
| `dataset.height_norm_m` | 5.0 (provisional) | Height divisor used when normalising a tile |
| `dataset.split` | explicit site lists | `train`, `val`, `test` lists of site names |

## 7. Modules

Each module lists what it reads, what it writes under `data/<site>/`, and its functions with their main idea.

### 7.1 `config.py`

Loads and validates the YAML. Nothing else in the package reads YAML.

| Function | Takes | Returns | Main idea |
| --- | --- | --- | --- |
| `load_config` | path, optional override path | config object | Merge overrides onto defaults; reject unknown keys and out-of-range values |
| `config_hash` | config object, list of key prefixes | short string | Hash only the keys a stage depends on, so unrelated changes do not force reruns |
| `rng_for` | seed, site name, tile id, stage name | numpy generator | The single source of randomness (section 4) |

### 7.2 `site.py`: read a generator folder

Reads `sites/<site>/`. Writes nothing.

| Function | Takes | Returns | Main idea |
| --- | --- | --- | --- |
| `find_heightmap_size` | site folder | east-west metres, north-south metres, height range | Parse the world file or `model.sdf` as XML; take the first heightmap size with three numbers |
| `read_height_png` | path | float array in 0 to 1, bit depth | Read 8-bit or 16-bit without losing precision |
| `read_aerial_png` | path | uint8 RGB array | Raise Pillow's size guard on purpose; drop any alpha channel |
| `load_raw_site` | site folder | raw-site object | Bundle both rasters with extents and per-raster ground resolution |
| `describe_raw_site` | raw-site object | dict | Report metres per pixel for each raster in both directions; printed by the runner and saved in the metadata |

The raw-site object holds unscaled data: height in metres above the site's lowest point, the aerial image, both extents, and the aerial image's metres per pixel. Fail with a clear message when a file is missing, the size cannot be found, or the height map is not square.

### 7.3 `align.py`: one grid for everything

Reads the raw site. Writes `height.npy`, `rgb.npy`, `valid.npy`, `tiles.jsonl`, `align.meta.json`, and a preview image.

| Function | Takes | Returns | Main idea |
| --- | --- | --- | --- |
| `grid_shape` | extents, crop, scale, cell size | rows, cols | Scaled extent divided by cell size; enforce the size cap |
| `resample_height` | raw site, grid shape, config | float32 height grid | For each cell centre, find the matching ground point and sample the height map with cubic interpolation; apply the vertical scale |
| `resample_rgb` | raw site, grid shape, config | uint8 colour grid | Same mapping into the aerial image; average when shrinking so fine detail does not alias, interpolate when enlarging |
| `validity_mask` | raw site, grid shape, config | bool grid | False where the aerial image is padding or outside the polygon. Detect large regions of exact gray, not single gray pixels |
| `build_site_grid` | raw site, config | site-grid object | Run the three above and bundle them with metadata |
| `cut_tiles` | valid mask, tile config | list of tile records | Slide a window; keep tiles that are fully valid. A record is an id plus the top-left row and column |
| `save_site_grid`, `load_site_grid` | folder | site-grid object | File wrappers; loading memory-maps the rasters |

The mapping is the heart of this stage. A cell centre at scaled `(x, y)` sits at unscaled ground point `(x / scale.xy, y / scale.xy)`, plus the crop offset. In the height map, pixels are samples at the corners of a mesh, so the ground extent spans `side - 1` intervals in each direction, with different metres per pixel east-west and north-south. In the aerial image, metres per pixel is the same in both directions.

Record in the metadata: the real-world resolution of each source raster, the scale factors, the cell size, and how many grid cells one source height sample spans. That last number tells the project how smooth the geometry is.

### 7.4 `geometry.py`: slope cost and blocked cells

*Loop era. Replaced by `terrain.py` (7.13); the planner reads these masks until it is switched over.*

Reads `height.npy`, `valid.npy`. Writes `slope_deg.npy`, `step_m.npy`, `geom_cost.npy`, `blocked.npy`, `blocked_inflated.npy`.

| Function | Takes | Returns | Main idea |
| --- | --- | --- | --- |
| `slope_map` | height grid, cell size | slope in degrees | Height gradient by central differences; angle of the steepest direction |
| `step_map` | height grid | metres | Largest height change per cell length to any of the 8 neighbours: the absolute difference, divided by the square root of 2 for diagonal neighbours. Changed 11-14: without the division a smooth slope facing a diagonal reads 41 % higher, and the 0.08 m step limit blocked everything over 15.8 degrees although the slope limit says 20 |
| `step_limit_as_slope_deg` | step limit, cell size | degrees | The slope of smooth ground at which the step limit starts to block: atan(step / cell). For reporting and tests |
| `geometry_cost` | slope, step, kart config, power | float32 in 0 to 1 | Slope as a fraction of the kart's limit, raised to the power; 1 at or beyond the limit |
| `blocked_mask` | slope, step, valid, kart config | bool | True where slope or step exceeds the limit, or the cell is not valid |
| `inflate_mask` | mask, radius in metres, cell size | bool | Grow blocked regions by a disc of that radius, so a path for the kart's centre keeps its body clear |

On generator terrain the step map will be close to zero everywhere, because the height source is smooth. Keep it anyway; real lidar maps will need it.

### 7.5 `belief.py`: the store of VLM scores

*Loop era, off the path. The VLM now gives one cost map per site (7.18). Kept as built, with its tests.*

Reads and appends to `data/<site>/belief.jsonl`. This file is the loop's memory.

The site grid is divided into square patches of `belief.patch_cells` cells; a patch id is its row and column in that coarser grid. The VLM, when it exists, will give a patch a danger score from 0 (easy ground) to 1 (do not drive here), many times over many rounds. This module stores those scores and turns each patch's history into one cost. It contains no model call.

| Function | Takes | Returns | Main idea |
| --- | --- | --- | --- |
| `patch_grid_shape` | site grid shape, patch size | rows, cols of patches | Patches at the right and bottom edges may be partial |
| `cell_to_patch`, `patch_cells` | cell or patch id | patch id or cell window | The two directions of the mapping |
| `append_scores` | belief path, list of score records | nothing | Append only; never rewrite earlier lines. Reject scores outside 0 to 1 and unknown patch ids |
| `load_belief` | belief path, optional last round | per-patch lists of scores | Reading "up to round n" reproduces the belief as it stood after that round |
| `bayesian_bootstrap_means` | scores for one patch, number of draws, generator | array of draws | Draw random weights that sum to 1, many times; each draw is the weighted mean of the scores. The spread of the draws says how sure the scores are |
| `upper_cvar` | draws, alpha | float | The average of the draws at or above the alpha quantile. Alpha 0 gives the plain mean; higher alpha leans toward the worst plausible value |
| `patch_risk` | scores for one patch, config, generator | mean, risk-adjusted cost, spread, count | Combine the prior with the scores, then apply the two functions above |
| `belief_to_grids` | belief, site grid shape, config | cost grid, uncertainty grid, count grid | Compute every patch's risk and paint it onto the cells of that patch; apply the optional soft edge |
| `patches_on_paths` | list of polylines in metres, config | patch ids with a crossing count | Which patches a set of paths passes through. The loop will use this to decide where the VLM looks |
| `belief_summary` | belief | dict | Patches scored, scores per patch, mean spread; for per-round reports |

A score record holds the patch id, the score, the round number, and free-form provenance (which model, which prompt, which call). The prior acts as `belief.prior_weight` extra scores of value `belief.prior_score`, so an unscored patch has the prior as its cost and a patch with many scores is barely affected by it.

This follows the scheme in *Bootstrapped LLM Semantics for Context-Aware Path Planning* (arXiv 2511.11967): repeated model scores are treated as noisy readings, and the cost is a cautious summary of their spread. The paper applies it to named objects scored once; here it is applied to patches of ground whose scores accumulate. Its public repository has no licence, so write this from the description above and do not copy code from it.

### 7.6 `semantics.py`: the semantic cost for one round

Reads the site grid and the belief. Writes `round_<n>/sem_cost.npy`, `round_<n>/sem_uncertainty.npy`, `round_<n>/semantics.meta.json`.

The contract every provider meets: given a site grid and a round number, return a semantic cost grid in 0 to 1, an uncertainty grid of the same shape, and a provenance record. Later stages depend only on this contract.

| Item | Kind | Main idea |
| --- | --- | --- |
| `SemanticProvider` | interface | One method, `compute(site_grid, round)`, returning cost, uncertainty and provenance |
| `BeliefSemantics` | provider, the default | Load the belief up to the given round and call `belief_to_grids`. With an empty belief it returns the prior everywhere |
| `ZeroSemantics` | provider | Cost and uncertainty are zero everywhere. Gives the geometry-only baseline |
| `FileSemantics` | provider | Load a cost raster from a path and check its shape and range. Used by tests and hand-made experiments |
| `make_provider` | function | Pick the provider named in the config; an unknown name is an error |

### 7.7 `fusion.py`: one cost map from geometry and semantics

Pure functions; writes only an optional preview.

| Function | Takes | Returns | Main idea |
| --- | --- | --- | --- |
| `fuse_cost` | geometry cost, semantic cost, two weights | float32 grid, at least 1 | `1 + w_g * geometry + w_s * semantics`. The 1 is the price of distance itself |
| `expert_cost_map` | fused cost, inflated blocked mask, optional keep-out mask | float32 grid with `inf` | Blocked and forbidden cells become `inf` |
| `obstacle_map` | blocked mask (not inflated), optional keep-out mask | bool grid | The model's obstacle input: what is forbidden, without the safety margin |
| `preset_weights` | config, preset name | two weights | Look up a named preset. The name `shortest` always means both weights zero |

The expert plans on the inflated mask; the model is shown the mask without inflation and has to learn the margin from the routes. Validity of any path is always judged against the inflated mask.

### 7.8 `expert.py`: queries and routes

Reads all rasters and `tiles.jsonl`. Writes `queries.jsonl` once per site, and `round_<n>/routes.jsonl` and `round_<n>/expert.meta.json` per round.

Queries are sampled once, using geometry only, and reused in every round. That is what makes rounds comparable: the same start and goal, a different cost map, a different route.

| Function | Takes | Returns | Main idea |
| --- | --- | --- | --- |
| `sample_keepout` | tile record, generator, config | list of rectangles | For a share of queries, draw a few random forbidden rectangles in tile cells |
| `sample_queries` | tile record, inflated blocked mask, generator, config | list of queries | Pick start and goal from free cells of the same connected region, at least the minimum distance apart. Keep-out zones are drawn first and must not cover either end |
| `weighted_astar` | cost grid with `inf`, start cell, goal cell, cell size | cell path and total cost, or nothing | The reference planner. See the rules below |
| `min_cost_paths_from` | cost grid, start cell, list of goal cells, cell size | one path and cost per goal | Fast batch planner using scikit-image's minimum-cost-path routine with the same edge rule. One search from a start serves many goals |
| `route_cost` | cost grid, polyline in metres, cell size | float | Cost of any path, not only grid paths: sample along it at a fraction of a cell and sum cost times distance. `inf` if it touches a blocked cell |
| `shortcut_route` | cell path, cost grid, tolerance | polyline | Replace stretches of the path with straight segments wherever the segment costs no more than the stretch, within the tolerance |
| `smooth_route` | polyline, cost grid, config | polyline, strength used | Fit a smooth curve through the shortcut path with fixed ends. Try strengths from strongest to weakest; accept the first whose cost is within the margin of the raw route. Fall back to the raw path |
| `resample_route` | polyline, number of points | `[n, 2]` array | Points evenly spaced along the path's length; first and last are exactly the start and goal |
| `detour_ratio` | polyline, start, goal | float | Path length over straight-line distance |
| `balance_by_detour` | candidate routes, config, generator | kept query ids | Group by detour ratio; cap the share of near-straight routes |
| `dedupe_routes` | routes for one query | routes | Merge routes that are closer than the threshold on average; remember every preset that produced them |
| `sample_tile_queries` | tile record, rasters, config | queries | Run once per site: sample candidates, plan them on the geometry-only cost, balance by detour ratio, keep the result |
| `plan_tile` | tile record, queries, rasters for one round, config | routes | Run every round: plan every kept query on that round's cost map, in the order below |
| `compare_rounds` | routes of two rounds | per-query differences | How far each query's route moved and how its cost changed between rounds; for per-round reports |

Rules for the planner, shared by both implementations:

- Moves go to the 8 neighbours. A move costs its length in metres times the average cost of the two cells.
- A move is allowed whenever both cells are free. There is no extra corner rule; the inflated mask supplies the margin.
- The A* heuristic is straight-line distance times the smallest finite cost in the grid. With that, A* returns a cheapest path.
- Planning is confined to the tile. A query with no path returns nothing and is dropped.
- A test must show both implementations give the same total cost on the same queries.

Order of work in `plan_tile`: for each query, plan every preset and the `shortest` baseline on the round's cost map; shortcut, smooth and resample every route; dedupe.

A query record holds the site, tile id, query id, start and goal as cells and as metres, and its keep-out rectangles. A route record holds the query id, the round number, the preset names that produced it, the weights, a flag marking the `shortest` baseline, raw and smoothed cost under its own preset, length, detour ratio, the smoothing strength used, the smoothed polyline in metres, and the resampled waypoints in the tile frame.

### 7.9 `dataset.py`: training samples for one round

*To change: a sample will hold ground height, labels and the obstacle map, and the colour tile goes. What follows describes the current code, built for the old inputs.*

Reads everything above for all sites. Writes `data/dataset/round_<n>/index.jsonl` and `report.json`.

The dataset does not copy rasters. A sample is a route record plus slices of the site's rasters, cut when the sample is loaded. Each round has its own index because the routes change; the maps do not.

| Function | Takes | Returns | Main idea |
| --- | --- | --- | --- |
| `build_index` | list of sites, round, config | index records | One record per training route of that round with its split; baseline routes are indexed but flagged as not for training |
| `load_sample` | index record, options | sample dict | Slice the tile from the site rasters and assemble the arrays below |
| `normalise_height` | height tile, config | float32 tile | Subtract the tile's mean, divide by the configured constant |
| `rasterise_keepout` | rectangles, tile shape | bool tile | Turn a query's forbidden rectangles into a mask |
| `apply_symmetry` | sample, index 0 to 7 | sample | One of the 8 rotations and flips, applied to every map and to every coordinate together |
| `iter_samples` | round, split name, options | iterator of samples | Framework-free loader; augmentation and the colour channel are options |
| `check_dataset` | index, config | report | The checks listed in section 9 |

A loaded sample holds: normalised height tile, obstacle tile (blocked cells plus the query's keep-out zones, not inflated), colour tile, start and goal in the tile frame, waypoints `[64, 2]` in the tile frame, and identifiers. The colour tile is a standard model input. The option `with_rgb=False` leaves it out, for the comparison model that sees only height and obstacles. The cost map is never part of a sample.

### 7.10 `metrics.py`

Pure functions on paths, used by the dataset checks now and by model evaluation later.

| Function | Returns | Main idea |
| --- | --- | --- |
| `path_length` | metres | Sum of segment lengths |
| `is_valid` | bool | No point of the densely sampled path lies in the inflated blocked mask |
| `cost_ratio` | float | Cost of a path over the cost of the expert's route, both on the same cost grid |
| `max_curvature` | 1 / metres | Sharpest turn, from the circle through each three consecutive resampled points |
| `slope_along` | max slope, total climb | Sample the slope and height grids along the path |
| `count_distinct` | int | Number of groups among several paths for one query, using the dedupe distance |

### 7.11 `viz.py`

Images for people, and later for the VLM, to look at. No interactive windows; every function writes a PNG.

| Function | Main idea |
| --- | --- |
| `hillshade` | Shaded relief from the height grid |
| `save_alignment_preview` | Hillshade blended over the colour grid, to check by eye that the two rasters line up |
| `save_cost_preview` | A cost grid as a heat map with blocked cells in a distinct colour |
| `save_routes_preview` | One tile's colour image with all routes for a query drawn on it, coloured by preset |
| `save_marked_tile` | One tile as two panels, colour and shaded relief, with the patch grid drawn, a number on each listed patch, and optional paths on top. Also returns the mapping from number to patch id. This is the image a VLM will be asked about, so marks must be legible and must not hide the ground under them |
| `save_belief_preview` | The cost grid and the count of scores per patch side by side, to see where the loop has looked |
| `make_blind_check_sheet` | For a random set of queries, pairs of images showing two routes in random left-right order, plus a separate answer key. The two routes can be any pair: expert against shortest path, or one round against another. Used for the project's human check |

### 7.12 `run_pipeline.py`

A command-line entry point: site name, config path, round number (default 0), a list of stages (default all), and `--force`. It runs the once-per-site stages if they are missing, then the per-round stages for the given round. It skips finished stages, prints the raw-site description and each stage's summary, and exits non-zero on any failure. Running it with no site lists the sites found.

It does not run the loop. It builds one round from whatever the belief file holds at that moment; something else, not built yet, will add scores to the belief between rounds.

### 7.13 `terrain.py`: the classified height map

Reads `height.npy`, `valid.npy`. Writes `ground.npy`, `label.npy`, `obstacle.npy`, `field.npy`, `slope_x.npy`, `slope_y.npy`, `terrain.meta.json`. Runner stage `terrain`, run only when named.

The kart's traversability rules, from the lab's `erl_gpu_maps` (`reach.py`; `terrain_cuda.py` holds the same steps as CUDA kernels), written again in numpy from their description. progress.md lists which rules are in and which a height grid cannot hold.

| Function | Takes | Returns | Main idea |
| --- | --- | --- | --- |
| `window_cells`, `window_offsets` | window in metres, cell size | radius in cells, offsets | The disk round a cell; the 3 x 3 cells when the radius is one cell or none |
| `median_ground` | height, known mask, window | float32 ground | Median of the known cells in the window; the lower middle value for an even count; NaN where unknown |
| `plane_slopes` | ground, known mask, window, limits | rise per metre east and south | Three least-squares passes per cell. The first keeps cells within the step limit plus the slope limit's rise over their distance; the next two keep cells within the step limit of the last plane. Fewer than 6 cells kept gives NaN |
| `hazards` | ground, labels, limits | labels, slopes | Step where a known cell within `step_cells` differs by more than the step limit; else slope where the plane is steeper than the slope limit |
| `gaps` | ground, labels, robot half width | bool grid | Unknown cells between two grounds more than the step limit apart and closer together than the robot's width |
| `obstacle_field` | labels, cell size, cap | float32 metres | Distance to the nearest step, slope or raised cell, less half a cell's diagonal |
| `obstacle_map` | labels | bool grid | Obstacles plus unknown and low cells. The model's obstacle input |
| `reached` | ground, start cell, step limit | bool grid | Ground joined to the start by 4-neighbour steps under the limit |
| `classify` | height, valid mask, cell size, config | ground, labels, field, slopes | The steps above in order |
| `robot_free`, `terrain_summary` | a classified map | bool grid, dict | Where the robot's centre fits; label shares, slope percentiles, the share of free ground in one connected region |
| `step_rule_slope_deg` | step limit, `step_cells`, cell size | degrees | The slope of smooth ground at which the step rule starts to fire. Below the slope limit means the cells are too coarse; the runner prints a note |

Label codes are the kart's: 0 unknown, 1 traversable, 2 step, 3 slope, 4 raised, 5 low. Raised and low are never produced here.

### 7.14 `view3d.py`: 3D views

Reads the terrain stage's files and, when present, `rgb.npy`. Writes `view3d.html` and `terrain_3d.png`. Runner stage `view3d`, run only when named; it runs `terrain` first when its files are missing.

| Function | Main idea |
| --- | --- |
| `build_layers` | Colour images of the map, one per layer: height, traversability labels, robot clearance, slope, and a semantic stand-in when colour is available |
| `write_view3d` | One HTML file with the mesh and the layers embedded and drawn with plain WebGL 2. No network, no library. Drag to turn, scroll to zoom, a slider for height exaggeration |
| `save_static_render` | A PNG with one shaded 3D surface per layer |
| `provisional_semantic_classes` | Five coarse classes guessed from aerial colour. A stand-in to look at; never written as data, never read by the pipeline |

Run both on the sample site at the kart's resolution:

```
uv run python -m terrainpath.run_pipeline Joshimath --override configs/kart_joshimath.yaml --stages terrain,view3d
```

### 7.15 Elevation-raster sites: `scripts/fetch_3dep.py` and `site.load_dem_site`

A second kind of site, for places with better elevation data than the generator gives. A site folder holds `dem.tif` (float32 metres, row 0 north, square, samples on the corners of a mesh) and `dem.json` (the extents in metres, the no-data value, where the data came from).

| Item | Main idea |
| --- | --- |
| `scripts/fetch_3dep.py NAME LAT LON` | Downloads a square of the USGS 3D Elevation Program's bare-earth elevation (1 m where it exists, public domain, no key) in the UTM zone of its centre and writes the two files into `sites/NAME/`. The only part of the project that uses the network |
| `site.is_dem_site`, `site.load_dem_site` | Reads the pair as a raw site. Heights are metres above the lowest sample; samples at the no-data value are not ground |
| `RawSite.has_aerial` | False for these sites. Their `aerial` is shaded relief made from the heights, so the stages that expect a colour grid still run; the 3D page leaves out the semantic stand-in |

Bare earth means buildings and trees are removed: a campus shows its canyons, embankments and graded pads, not its buildings.

### 7.16 `scan.py`: map-sized windows of a large site

Reads a site folder. Writes `label.npy`, `free.npy`, `ground_small.npy`, `scan.json`, `scan_overview.png` under `<data_dir>/scan/<site>/`, and one ordinary site crop per picked window under `<data_dir>/candidates/<site>_r<row>_c<col>/` (the window's top-left cell; candidates from before 11-18 are named `<site>_<nn>`). Run as `uv run python -m terrainpath.scan SITE [SITE ...] --override configs/kart_tenth.yaml`; `--all` takes every site already scanned and `--gallery` rewrites the gallery afterwards.

Two kinds of window are picked (11-18): obstacle maps, with things to drive round but no block or barrier that takes over the map, and open maps, almost all traversable with hills.

| Function | Main idea |
| --- | --- |
| `tile_margin` | Cells a tile needs round it so its own cells match one pass over the site: twice the ground window, the step rule's reach and the robot's half width |
| `classify_site` | The kart's rules on the whole scan area, tile by tile, `scan.workers` tiles at once. Each worker holds only the heights |
| `block_counts`, `window_sums` | Counts per `stride` block, summed over every window, so window shares cost almost nothing |
| `hill_m` | Height range of a window's coarse ground once the least-squares plane is taken off |
| `window_kind` | `open` (obstacle share at most `scan.open_obstacle_max` and hill at least `scan.open_min_hill_m`), `obstacles` (free share in range) or none, from the cheap measures alone |
| `largest_region`, `largest_patch_share` | The largest 8-connected free region and its share of the free cells; the largest 8-connected obstacle patch as a share of the window |
| `route_detours` | For random far-apart pairs in the region, from `scan.n_sources` starts with one `skimage` route search each: the shortest 8-neighbour route over the 8-neighbour straight distance, so a clear straight route is exactly 1 |
| `window_measures`, `window_passes` | The above for one window (detour median, 90th percentile and bending share), and its kind's limits: connected share for both; patch share and 90th percentile detour for obstacle maps |
| `measure_windows` | Cheap shares, relief and hill for every window; the region and route measures for windows that have a kind, `scan.workers` at once. Measures saved in `scan.json` are reused when its `measure_hash` (labels plus `MEASURE_PREFIXES`) matches, so changing a limit or a count takes seconds |
| `pick_windows` | Obstacle maps by the share of routes longer than `scan.bend_detour`, most first, up to `scan.top_k`; then open maps by hill, up to `scan.open_top_k`; none overlapping a window picked before it |
| `candidate_name` | `<site>_r<row>_c<col>`, so a window keeps its name when the limits change |
| `save_overview` | The whole area's labels over shaded relief with the picks numbered, obstacle maps in cyan and open maps in pink |
| `run_scan` | All of the above; then each pick is built by the ordinary runner as a crop, with its 3D page |

### 7.17 Many places at once: `scripts/build_places.py` and `gallery.py`

| Item | Main idea |
| --- | --- |
| `fetch_3dep.py --aim` (`aim`) | The point given is a hint. A coarse square 2.5 times as wide is fetched at 4 m, and the site is cut where the share of ground steeper than 15 degrees is nearest 12 %, so the square holds hazards without being mostly blocked |
| `fetch_3dep.best_resolution_m` | The finest data the service holds at a point. A place with nothing as fine as 1 m is skipped, since the service would fill it with coarser data without saying so |
| `scripts/build_places.py` | Works down a list of places (name, rough position, kind of ground) until `--want` are done: check 1 m data, fetch aimed, skip a square under 2 % or over 45 % steeper than 20 degrees, scan. It can be run again after a failure; finished places are left alone. Outcomes go to `<data_dir>/places_log.json` |
| `gallery.write_gallery` | `<data_dir>/index.html`: every scanned place with its overview image, and a top-down thumbnail of each candidate linking to its 3D page. Opens straight from disk |

Run: `uv run python scripts/build_places.py --want 12`, then open `data/kart10/index.html`.

### 7.18 `vlm.py`: a model's cost function from two images

Step 6. Claude is the VLM: a fresh Claude Opus agent, given nothing but a short fixed prompt and two images, writes each map's cost as a function of position. The first version asked for a 16 x 16 grid of ratings. That form is replaced (progress.md, revision 12), and replies in it are no longer read.

The function is `cost(x, y) = clamp(base + Σ weight · f(input) · g(input) · …, 0, 1)`. Positions are metres from the map's north-west corner, x east and y south, the same frame as `slope_x` and `slope_y`. A term is one library function of one input, times the functions in its `times` list. Inputs are the position `xy` (for shapes placed on the map), `x` or `y` alone, `slope` in degrees, `height` above the map's lowest point, and `clearance` to the nearest obstacle cell (0 on obstacles, capped at `terrain.field_cap_m`).

| Function | Of | Parameters | Value (u is the input's value) |
| --- | --- | --- | --- |
| `gaussian` | xy | x0, y0, sigma | exp(-d² / 2σ²), d the distance from (x0, y0) |
| `gaussian_mixture` | xy | bumps: list of {x0, y0, sigma, a} | Σ a · exp(-d² / 2σ²) |
| `anisotropic_rbf` | xy | x0, y0, bearing, along, across | exp(-(s² / 2 along² + t² / 2 across²)), s and t along and across an axis at `bearing` degrees clockwise from north |
| `gaussian` | value | at, width | exp(-(u - at)² / 2 width²) |
| `exponential` | value | scale | exp(-u / scale) |
| `inverse_distance` | value | scale, power = 1 | (scale / (u + scale))^power |
| `logistic` (`sigmoid`) | value | at, width | 1 / (1 + exp(-(u - at) / width)); negative width falls |
| `relu` | value | at | max(0, u - at) |
| `hinge` | value | at | max(0, at - u) |
| `softplus` | value | at, width | width · ln(1 + exp((u - at) / width)) |
| `tanh` | value | at, scale | tanh(max(0, u - at) / scale) |
| `step` | value | from, to (either may be left out) | 1 on [from, to), else 0 |
| `clamp` | value | lo, hi | 0 at or below lo, 1 at or above hi, straight between |
| `quadratic` | value | scale, at = 0 | ((u - at) / scale)² |
| `power` | value | scale, p, at = 0 | (max(0, u - at) / scale)^p |
| `absolute` | value | at, scale | abs(u - at) / scale |
| `logarithmic` | value | scale, at = 0 | ln(1 + max(0, u - at) / scale) |
| `piecewise` | value | points: list of [u, value], u increasing | Straight between points, flat beyond the ends |

| Function | Main idea |
| --- | --- |
| `render_inputs` | `height.png`: the median ground, coloured by height with a scale in metres, lightly shaded from the north-west. `obstacle.png`: the obstacle map in black and white. Both 1024 px, north up, with the same grid over them, a line every 2 m, labelled in metres: x along the top, y down the left |
| `make_inputs` | Writes the two images and `prompt.md`, the prompt with the paths the model is given (`PROMPT`). The prompt's function table comes from the library itself (`function_table`), so the two cannot drift apart. The robot's width and the obstacle limits come from the candidate's metadata; its length is `kart.length_m` or `--length-m` |
| `parse_reply`, `spec_from_dict` | The function from the reply's JSON, checked against the library: a known function with the right kind of input, every required parameter a finite number, no unknown keys, positive scales, increasing piecewise points, and at most 100 functions in all (`MAX_FUNCTIONS`, counting those under `times`). A function may appear any number of times. Defaults are filled in and `sigmoid` becomes `logistic`. Any fault is an error naming the term |
| `count_functions` | How many functions an answer uses: in all, the number of terms, and how often each library function appears |
| `TerrainInputs` | Slope, height and clearance on the map's cells (`on_cells`), or at any points by bilinear interpolation between cell centres (`at`) |
| `cost_at`, `cost_raster`, `term_values` | The cost at any points; at every cell centre as float32 (`cost_vlm.npy`, loadable by `FileSemantics`); each term's share |
| `ingest` | Saves the reply as received (`reply.txt`), then the cost picture (`cost.png`, one pixel per 0.05 m cell), the result page (`vlm_result.html`), the raster for the planner (`cost_vlm.npy`) and the 3D page with the cost as a layer. No file of the function is written: the function exists only in the reply. The reply is saved before it is checked, so a bad reply is kept |
| `save_cost_png`, `write_result_page` | The cost picture, and `vlm_result.html`: one self-contained page with the images embedded. At the top, the run's model and tokens, the number of functions used and the mean cost on free ground and on obstacles; then how the terms stack up (`vlm_terms`, next row); then the cost picture with metre axes and over the relief, the inputs and the model's notes |
| `vlm_terms.write_terms_page` | The interactive part of `vlm_result.html`: how the terms stack up. The cost from the terms ticked (or terms 1 to k on a slider, in the model's order), every term's value at the point under the pointer as signed bars with the sum and the clamped cost, and one row per term with its own map (red raises the cost, blue lowers it, scaled to the term's largest value) and its mean on free, flat (under 5°) and steep (8° and over) ground. Self-contained: the terms are embedded as 0.1 m block means (0.2 m past 24 terms) and summed in the browser. The markup and script are `vlm_terms_template.html` and `.js` |
| `vlm_gallery.write_gallery` | `<out>/index.html`: every result grouped by place, with its cost picture (linked, not embedded), why the window was chosen (`selection.txt`), the functions used, the mean costs and the correlation with the obstacle map; each links to its `vlm_result.html`. No network |
| `compare_stats`, `save_comparison` | Work from `cost_vlm.npy`, so they read folders from the grid prompt (`data/vlm/`) and the function prompt alike |

The cost picture has one pixel per map cell. Slope, height and clearance exist only at the cells, so a finer picture would only interpolate, and a coarser one would blur banks 0.2 m wide.

`scripts/run_vlm.py` makes the call. It writes the inputs with bare image names (`height.png`, `obstacle.png`), sends the prompt and both images to an OpenAI vision model in one Chat Completions request (default `gpt-5.5-2026-04-23` at the model's own reasoning effort), saves the run's model, tokens and time in `api_call.txt`, and ingests the reply. The key comes from `OPENAI_API_KEY` or `.env` and is never printed. Nothing in the request names the place. The context is kept under `--max-context-tokens` (default 250000): the input is estimated high (`estimate_input_tokens`), the run stops if the input alone is over the limit, and `--max-output-tokens` (default 32000, reasoning tokens included) is lowered so input plus output fits.

The first trials (grid answers, `data/vlm/`) used fresh Claude Opus agents instead, with the images copied to a neutral scratch folder; those agents could see this project's CLAUDE.md.

### 7.19 Planning tests on the VLM costs: `scripts/astar_tests.py` and `scripts/route_explorer.py`

Checks of how `expert.py`'s planners behave on the VLM cost maps. Neither changes the pipeline, and neither uses the network. Both find a site's map rasters at `<candidates>/<site>/<place>/` (default `data/kart10/candidates`) and its cost at `<root>/<site>/cost_vlm.npy` (default `data/vlm_function`).

Both compare the same cell costs; every one uses the same edge rule (a move costs its length times the mean of the two cells' costs):

| Name | Cell cost | Blocked |
| --- | --- | --- |
| m1 | raw VLM cost | nothing |
| m2 | raw VLM cost | obstacle cells |
| m3 | `1 + w · VLM` (the `fuse_cost` form with no geometry) | obstacle cells |
| m4 (`astar_tests.py` only) | as m3 | obstacle cells and cells whose clearance (`field.npy`) is under the margin |

| Script | Main idea |
| --- | --- |
| `astar_tests.py` | For every site (or `--sites`): `--queries` random queries (default 10), start and goal free under m4 and at least `--min-m` apart (default 8 m), seeded by the CRC32 of the site name. Plans each with all four costs using `min_cost_paths_from`, one search per query and cost, `--workers` sites at a time. Defaults `--w 4`, `--margin 0.215` (half the kart's width). Writes `<site>/astar_batch.png` (the first three queries over the cost, obstacles and margin), `<root>/astar_tests.csv` (one row per query and cost: straight-line distance, reached, length, detour ratio, path cost, obstacle cells crossed, least clearance, mean VLM cost) and `<root>/astar_tests.html` (the summary table, then one card per site, worst raw-cost detour first) |
| `route_explorer.py` | For each named site, `<root>/<site>/route_explorer.html`: a self-contained page (about 6 MB) where start and goal are dragged and m1 to m3 are replanned in the browser, with a slider for w, a keep-out margin slider and a choice of background (shaded height, satellite colour, VLM cost). The browser A* uses the same edge rule, heuristic and tie order as `weighted_astar`. Three reference queries are planned in Python with `weighted_astar` (w = 4, no margin), and the page shows both costs for them as a check. The markup and script are `scripts/route_explorer_template.html` |

## 8. Build order

Each step is done when its tests pass.

1. `config.py` and both config files.
2. Synthetic site fixtures in `tests/conftest.py` (section 9), then `site.py`.
3. `align.py`, with the alignment preview from `viz.py`.
4. `geometry.py`.
5. `belief.py`, then `semantics.py`.
6. `fusion.py`.
7. `expert.py`: `weighted_astar` and `route_cost` first, then the batch planner, then smoothing, then sampling and balancing, then per-round planning.
8. `metrics.py`.
9. `dataset.py`.
10. The rest of `viz.py`, then `run_pipeline.py`.
11. An end-to-end run of round 0 on the Joshimath sample with `dev_joshimath.yaml` and an empty belief.
12. A two-round dry run with made-up scores: append scores that make one area expensive, build round 1, and confirm routes move away from it.

## 9. Tests

Tests use small synthetic sites written to a temporary folder in the generator's own file layout, so the loader is tested too. No test needs a real site or the network.

Fixtures to provide: a flat plane; a plane tilted by a known angle; a plane with a wall of blocked cells and one gap; a non-square site whose aerial image carries gray padding; a site with a cheap stripe supplied through `FileSemantics`.

| Module | Must hold |
| --- | --- |
| `site` | 16-bit and 8-bit height maps both load; the non-square fixture reports different metres per pixel in the two directions for height and equal ones for colour |
| `align` | A coloured marker and a height bump placed at the same ground point land on the same grid cell; padding is marked not valid; the size cap raises a clear error; changing the scale factor changes the grid size as expected |
| `geometry` | The tilted plane gives its known angle within 0.5 degrees away from the edges; equal horizontal and vertical scale leaves slope unchanged; inflation grows a single blocked cell into a disc of the right radius |
| `belief` | With alpha 0 the risk cost equals the mean; a larger alpha never lowers it; identical scores give zero spread; an unscored patch costs the prior; many scores outweigh the prior; conflicting scores cost more than agreeing scores with the same mean; loading up to round n ignores later scores; appending never changes earlier lines; a path through known cells reports exactly the patches it crosses |
| `semantics` | Belief provider with an empty belief returns the prior everywhere; zero provider returns zeros; file provider rejects a wrong shape |
| `fusion` | Cost is 1 on free flat ground with zero weights; blocked cells are `inf`; the model's obstacle map is never inflated |
| `expert` | On uniform cost the path length is within the known grid bound of the straight line; with a cheap stripe the route uses it; with a wall the route passes the gap; an enclosed goal returns nothing; both planners agree on cost; smoothing never exceeds the margin and never enters blocked cells; resampling gives exactly the requested points with exact ends and even spacing |
| `dataset` | Applying a symmetry and reading the obstacle tile at the transformed waypoints equals reading the original at the original waypoints, for all 8; the four rotations compose to the identity; keep-out zones appear in the obstacle tile |
| whole pipeline | Two runs with the same seed give identical files; a different seed gives different queries; building round 1 leaves every round 0 file untouched; queries are identical across rounds; after high scores are appended for a stripe of patches, round 1 routes cross that stripe less than round 0 routes |

`check_dataset` reports, and fails on, any of these: a training route that crosses the inflated blocked mask or a keep-out zone; a route whose ends are not its query's start and goal; a smoothed route costlier than the margin allows; a waypoint outside the tile frame; a site that appears in more than one split.

## 10. Left for later

These are deliberately absent. Leave the named extension points and nothing more. The loop driver and patch selection (`patches_on_paths`, the count grid) are dropped with the loop; `belief.py` stays only as the record of that design.

| Item | Extension point | Waiting on |
| --- | --- | --- |
| Choosing the 10 sites | `data/kart10/index.html` (the gallery) | A decision by eye; see progress.md |
| Planner and dataset on the new maps | `expert.py` reads `obstacle.npy` and `field.npy`; `dataset.py` builds samples from ground height, labels and the obstacle map | The 10 sites and the VLM cost maps |
| Diffusion model and training | `iter_samples` | Roadmap Phase 3 |
| The outside yardstick | `make_blind_check_sheet` and `metrics.py` | progress.md, hard question 2 |
| Gazebo evaluation | `metrics.py`, plus a site-frame to Gazebo-frame conversion | Kart model and limits |
| Real-kart maps | A second loader beside `site.py` that fills the same site-grid object | What the lab's lidar system outputs |
