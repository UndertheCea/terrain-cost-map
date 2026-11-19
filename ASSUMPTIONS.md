# Assumptions, added config keys and spec notes

Maintained by the supervisor. Records every place where implementation.md was silent or ambiguous and the choice made. Subagents read this; they do not edit it, they report new assumptions back.

## Environment

- Python 3.11.18 via uv 0.13.8. Run everything as `uv run ...` from the repo root (if `uv` is not found, prepend `$HOME/.local/bin` to PATH).
- No build backend: the package `terrainpath/` is imported from the repo root. pytest has `pythonpath = ["."]`. The runner is `uv run python -m terrainpath.run_pipeline`.
- `sites/` and `data/` are git-ignored. `sites/Joshimath` is the generator's sample at commit dedcccc04855f93123c0fa350265b3efb0dc51bd; its files are read-only.

## Facts checked on the Joshimath sample

- `height_map.png`: mode `I;16`, 2049 x 2049, values 11..65491. `aerial.png`: RGB, 7474 x 7474. World file `<size>15396.6 11365.07 3325.2</size>`. `model.config` exists but there is no `model.sdf`.
- Aerial metres per pixel = 15396.6 / 7474 = 2.060. Gray (128,128,128) padding fills the bottom ~1957 rows.
- Joshimath is steep: median slope 34.6 deg; only 7 % of the site is under 15.8 deg and 13 % under 20 deg. Most of the full site would be blocked for the kart.
- Dev crop chosen by scanning all fully valid 1280 m windows for the largest share under 15.8 deg: `[8800, 9800, 10080, 11080]` (62 % under 15.8 deg, mean 14.3 deg, 330 m relief). At 1/4 scale: 320 m, 1600 x 1600 cells, 25 tiles.
- Full site at scale 0.25 and 0.2 m cells is ~19245 x 14206 cells, above `grid.max_cells_per_side` (8192). `dev_joshimath.yaml` therefore sets `site.crop_m`.

## Interpretations (spec silent or ambiguous)

| # | Topic | Choice |
| --- | --- | --- |
| A1 | Height scaling | metres = pixel / (2^bitdepth - 1) x height range (the "maximum value" in section 5 is the bit-depth maximum, not the image's own max) |
| A2 | Height map geometry | Pixel (r, c) is the mesh corner at ground point X = c * EW/(side-1), Y = r * NS/(side-1). Cubic spline (order 3), edges clamped ("nearest") |
| A3 | Aerial geometry | Pixel (r, c) covers [c*m, (c+1)*m) x [r*m, (r+1)*m) with m = max(EW, NS)/side; its centre is at ((c+0.5)m, (r+0.5)m) |
| A4 | Validity mask | Exact-gray pixels form connected regions (8-connectivity); regions of at least `validity.min_gray_region_px` aerial pixels are invalid; pixels beyond the real extent (padding) are always invalid. A grid cell is invalid if any invalid aerial pixel touches its footprint (enlarging: the pixel under the cell centre) |
| A5 | Crop units | `site.crop_m` is `[x0, y0, x1, y1]` in unscaled metres from the north-west corner, x east, y south (same frame as section 4, before scaling) |
| A6 | Bootstrap prior | Dirichlet weights with concentration 1 per real score and `belief.prior_weight` for one prior pseudo-score of value `belief.prior_score`. Handles fractional prior weight. A patch with no scores costs exactly the prior with spread 0 |
| A7 | Per-patch randomness | Bootstrap generator = `rng_for(seed, site, f"patch_{pr}_{pc}", "belief")`, so adding scores to one patch never changes another patch's cost |
| A8 | Uncertainty grid | Standard deviation of the bootstrap draws. Unscored patches therefore have uncertainty 0; the count grid tells them apart |
| A9 | Soft edge | Gaussian blur of the painted patch-cost grid with sigma = `belief.soft_edge_cells` (0 = off) |
| A10 | Tolerances | `expert.smooth.shortcut_tol` and `expert.smooth.cost_margin` are relative (0.02 = 2 % more cost) |
| A11 | Near-straight route | detour ratio below the first edge of `expert.detour_bins` |
| A12 | Smoothing strength | Smoothing-spline factor in m^2 per point (scipy `splprep` with `s = strength * n_points`), ends pinned exactly to start and goal |
| A13 | Keep-out sizes | `expert.keepout.size_m` is in scaled metres; rectangles are stored in tile cells |
| A14 | Meta files | `<stage>.meta.json` holds no timestamps or absolute paths, so reruns are byte-identical |
| A15 | Dataset stage in the runner | Indexes every site named in `dataset.split` for the round |
| A16 | Upper CVaR | Mean of the top `ceil((1 - alpha) * n)` sorted draws; exactly the mean at alpha 0 and monotone in alpha by construction (the quantile-threshold form can break monotonicity on ties) |
| A17 | `patches_on_paths` boundary rule | Patches are half-open; a path running exactly along a patch boundary belongs to the south/east patch; touching a corner does not count |
| A18 | Planner frame | Planners and `route_cost` work in the frame of the grid they are given; tile callers pass the tile sub-grid and shift by the tile origin |
| A19 | `inf` in the batch planner | scikit-image `MCP_Geometric` gets `-1` for blocked cells (negative = impassable, its documented behaviour); verified edge cost = length x mean of the two cells, identical to A* |
| A20 | Smoothing fallback | "Fall back to the raw path" = the shortcut polyline given to `smooth_route` (its cost is within `shortcut_tol` < `cost_margin` of the raw route), strength recorded as null. Margin is measured against `route_cost` of the raw cell-centre polyline, so both sides use the same sampling |
| A21 | Extra semantic output | `round_<n>/sem_count.npy` (scores per cell's patch) is written beside the two specified rasters; the belief preview needs it |
| A22 | Semantics rerun rule | Skips only if config hash AND a content hash of belief records with round <= n match; records of later rounds never touch round n |
| A23 | Writing over memory-mapped files on Windows | Arrays are written to a temp file and `os.replace`d; if Windows refuses because the old file is still mapped, equal-size bytes are written in place |
| A24 | `fusion.presets` override | A YAML override merges presets by name onto the defaults; it cannot remove a default preset |
| A26 | Boundary points in validity checks | `is_clear` (used by smoothing, `metrics.is_valid` and `check_dataset`) treats a sample within 1e-6 m of a cell boundary as clear if any touching cell is free. Found on Joshimath round 0: a diagonal move between two free cells (allowed, no corner rule) passes exactly through the corner of two blocked cells, and float rounding (92.8 / 0.2 = 463.99999999999994) made the same polyline pass in the tile frame and fail in the site frame; `check_dataset` failed 7 routes on it |
| A25 | `all_presets(cfg)` | Configured presets in config order, then `shortest` (both weights 0) |

## Added config keys (not in section 6)

| Key | Default | Why |
| --- | --- | --- |
| `paths.sites_dir`, `paths.data_dir` | `sites`, `data` | Where the runner reads and writes |
| `site.max_image_pixels` | 400000000 | Pillow's size guard, raised deliberately (section 5) |
| `site.gray_value` | 128 | Padding / outside-polygon colour |
| `validity.min_gray_region_px` | 64 | A4: smallest gray region treated as invalid |
| `align.chunk_rows` | 512 | Rows resampled per chunk, to bound memory; does not change results |
| `expert.route_sample_frac` | 0.25 | `route_cost` / `is_valid` sample step, as a fraction of a cell |
| `expert.smooth.shortcut_lookahead` | 40 | Shortcutting scans candidate end points upward and stops after this many consecutive failures; the exact scan took 6.4 s on a 646-cell path, this takes 0.55 s. Provisional |
| `expert.valid_sample_frac` | 0.1 | Dense clearance check (no point of a path in a blocked cell), as a fraction of a cell. `route_cost`'s 0.25-cell sampling can clip a blocked corner unseen; a test caught exactly that |
| `expert.query_preset` | `balanced` | Section 7.8 says query candidates are planned "on the geometry-only cost" without a weight; this preset's geometry weight is used, semantic weight 0 |
| `expert.max_attempts_per_query` | 50 | Retry limit when drawing a start and a far-enough goal in the same free region |
| `expert.planner` | `batch` | Which planner `plan_tile` uses: `batch` (scikit-image) or `astar` |
| `expert.smooth.strengths` | [1.0, 0.25, 0.1, 0.04, 0.01] | The guide only says "a decreasing list"; A12 units |
| `viz.*` | see default.yaml | Hillshade angles, preview size, preset shown in cost previews, blind-check sample size |

## Spec notes (possible problems in implementation.md)

- N2. Queries are "computed once per site and never change", but the query stage's config hash covers all of `expert.*` and `fusion.*`. Changing e.g. a smoothing setting or a preset weight between rounds therefore resamples the queries and breaks round-to-round comparability. Keep those keys fixed across the rounds of one run (the runner uses one config for all rounds).
- N4. `expert.max_straight_share` caps near-straight routes as a share of the KEPT total, so on flat or open ground, where nearly every candidate is near-straight, the cap shrinks the kept total toward zero (a flat synthetic site kept about 1 query of 64 candidates; the pipeline tests set the share to 1.0). Joshimath is unaffected (996 queries, 39 % near-straight). If flat sites are used, either raise `expert.candidate_factor` or read the cap as "at most this share of `queries_per_tile`".
- N0. Height map: section 5 says "pixel value 0 is the lowest point and the maximum value is the highest", but Joshimath's values run 11..65491, not 0..65535. A1 (divide by 2^bitdepth - 1) keeps heights as Gazebo reads them; heights are then "above the site's lowest point" only approximately (offset of 11/65535 x 3325 m = 0.56 m, irrelevant for slope).

- N1. `kart.max_step_m` 0.08 vs `kart.max_slope_deg` 20 at 0.2 m cells: the diagonal neighbour is 0.283 m away, so a smooth 15.8 degree slope already gave a 0.08 m step, and the step limit, not the slope limit, set the effective maximum slope. **Resolved by the user (2026-11-14):** `step_map` now divides diagonal differences by sqrt(2) (height change per cell length), which departs from section 7.4's wording. The step limit now corresponds to atan(0.08 / 0.2) = 21.8 deg on smooth ground, above the 20 deg slope limit, so the slope limit governs again. `geometry.step_limit_as_slope_deg` reports this.
- N3. `tests/test_loop_properties.py` (added by the user's planning session) has 13 loop-level property tests of belief -> semantics -> fusion -> planner. An intermediate version had 3 failures in `test_loop_finds_the_good_route_without_scoring_everything`; the committed version passes. They are part of the suite gate from here on. implementation.md (sections 5 and 7.4, `kart.max_step_m`) was updated to match N0 and N1.

## Runs on Joshimath (dev crop, `configs/dev_joshimath.yaml`)

Step 11, round 0, empty belief (`uv run python -m terrainpath.run_pipeline Joshimath --override configs/dev_joshimath.yaml --round 0`):

- align 2.8 s (1600 x 1600 cells, 25 tiles, all valid); geometry 0.4 s (22.0 % blocked, 23.5 % after inflation, median slope 13.3 deg); queries 9.4 min (996 queries; detour groups 391 / 305 / 202 / 98, near-straight 39 %; 29 % with keep-out zones).
- expert 8.4–16 min: 2738 routes (1742 training, 996 `shortest` baselines), no query dropped. Preset groups: 941 routes from one preset, 356 shared by two, 445 by all three.
- Smoothing: 1416 routes at the strongest strength, 347 at weaker ones, 975 (36 %) fell back to the shortcut polyline because no spline stayed within the 5 % cost margin.
- First run failed `check_dataset` on 7 routes (corner touches, A26); after the fix the replanned routes were byte-identical and the check passed.

Step 12, two-round dry run (`scripts/dry_run_scores.py`, then round 1, then `scripts/dry_run_check.py`): 640 made-up scores of 1.0 (round 1, provenance `dry_run_made_up`) on the 8 x 8-patch block (25.6 m square, x 108.8–134.4 m, y 211.2–236.8 m) most crossed by round-0 routes.

- Round 1 took 9.6 min. For the 232 (query, preset) pairs whose round-0 route crossed the block, length inside it fell from 6775 m to 4373 m (-35 %): 211 pairs less, 3 more, 6 left it entirely. By preset: cautious -40 %, balanced -37 %, direct -29 % (ordered by semantic weight, as expected).
- 61 of the 78 crossing queries have both ends outside the block yet still cross it, more briefly: on this crop the block sits between blocked ridges, so going around costs more than the semantic penalty.
- All 996 `shortest` baselines identical across rounds; `queries.jsonl` and every round-0 and site file byte-identical after building round 1 (46 files hashed before and after). Dataset check passed for round 1 (2743 records).
- Artifact noticed in previews: pinning the spline's end exactly to the goal can leave a short hook at the end of a smoothed route (within the cost margin; `metrics.max_curvature` would flag it).

## Classified height map (2026-11-16, `terrain.py`, `view3d.py`)

Added after the redesign in progress.md revision 6. Source of the rules: the lab's private `erl_sdf_navigation`, `ros/erl_gpu_maps/erl_gpu_maps/reach.py` at commit d91eeee.

| # | Topic | Choice |
| --- | --- | --- |
| T1 | Which rules | Ground median, step, slope (robust plane), gap, obstacle field. Not ported, because a height grid has one height per cell and no track: candidates, levels, layers, raised and low cells, the band's surfaces and skirt, proof, driven |
| T2 | Limits | The lab config's (`erl_ground_nav/config/jackal.yaml`): width 0.43 m, step 0.06 m, slope 0.35 rad; `ground_window` 0.333 m, `STEP_CELLS` 2, `max_distance` 2.5 m. They are the Jackal's; the kart's own are not known here |
| T3 | Cell size | The rules assume the kart map's 0.05 m cells. `step_cells` stays in cells, as in the source, so coarser cells make the step rule stricter than the slope rule; the runner prints a note when that happens |
| T4 | Arithmetic | float64 sums in the plane fit and numpy's sort for the median. The source is float32 and matches its CUDA kernels bit for bit; this port agrees with it in method, not bit for bit |
| T5 | Median of an even count | The lower middle value, as `torch.nanmedian` |
| T6 | Unknown ground | `label` 0 and no obstacle in `field.npy`, as in the source; `obstacle.npy` (the model's input) counts it as an obstacle |
| T7 | Axes | `slope_x` is rise per metre east (columns), `slope_y` per metre south (rows), the site frame of implementation.md section 4 |
| T8 | Stages | `terrain` and `view3d` run only when named in `--stages`, so the default run and its outputs are unchanged |
| T9 | Semantic layer in the 3D page | A stand-in guessed from aerial colour (`provisional_semantic_classes`). Not written as a raster, not read by any stage |

Added config keys: the `terrain.*` section (implementation.md section 6). Added config file: `configs/kart_joshimath.yaml` (scale 1/40, 0.05 m cells, outputs under `data/kart/`).

Run on Joshimath (`--override configs/kart_joshimath.yaml --stages terrain,view3d`): 640 x 640 cells, 32 m, relief 8.2 m; traversable 79.8 %, step 10.8 %, slope 9.4 %; the kart's centre fits on 70.5 %, 97.9 % of it in one connected region; terrain stage about 11 s.

## Elevation-raster sites and the window scan (2026-11-16, `scripts/fetch_3dep.py`, `site.py`, `scan.py`)

The user asked for sites in the USA with more accurate elevation than the generator's, UCSD among them, and approved the download.

| # | Topic | Choice |
| --- | --- | --- |
| S1 | Data | USGS 3D Elevation Program, bare-earth DEM, from its dynamic image service (`elevation.nationalmap.gov`, `3DEPElevation/ImageServer/exportImage`). Public domain, no key. 1 m where it exists; the service fills in coarser data elsewhere without saying so, so check a site's detail before trusting it |
| S2 | Cut | A square in the UTM zone of its centre (NAD83), bilinear, with one sample more than metres a side so the samples sit on mesh corners like the generator's height map |
| S3 | Bare earth | Buildings and trees are not in the data. Where a building stood the ground is a flat or faceted pad. Not corrected |
| S4 | No aerial | A DEM site's `aerial` is tinted shaded relief (never the exact gray that marks "no ground"), with gray where a sample has no data, so alignment and validity run unchanged. `rgb.npy` for these sites is relief, not a photograph; `has_aerial` False in `align.meta.json` says so |
| S5 | Heights | Metres above the site's lowest sample, kept as float (no 16-bit step) |
| S6 | Scan tiles | Classified with a margin of `tile_margin` cells (28 at 0.05 m cells). Tile cell centres are computed from a crop offset, so heights can differ from one pass by float rounding; the test allows 1 cell in 10000 to differ |
| S7 | "Blocked share" | The scan's measure of how much a window makes routes go around things: straight lines between random far-apart free cells of the largest free region, sampled once per cell of length, against the mask of where the kart's centre fits. Replaced 11-18 by the detour (S10) |
| S8 | Picking | Greedy by blocked share with no overlap. It favours the most cluttered passing windows; the table in `scan.json` holds every window for choosing by eye instead. Replaced 11-18 (S12) |
| S9 | Candidates | Each picked window is rebuilt as an ordinary site crop, so its edges lack the context the scan's tiles had; labels can differ within the margin of the crop's edge |
| S10 | Detour (11-18) | The user turned down maps where "the kart can never climb to the other side" and where "the ditch seems impassable". Measured as route length over straight length for 320 random pairs at least 40 % of the window apart, from 16 random starts, in the largest region of the free mask at full resolution (8-neighbour route search, `skimage.graph.MCP_Geometric`). The straight length is the 8-neighbour one, so a clear line is exactly 1. Shrinking the mask by 4 for speed closed gaps and made many pairs unreachable, so it is not shrunk |
| S11 | The limits (11-18) | Set on the first 110 candidates so that the ones the user turned down fail and the rest mostly pass: free share at least 0.7, largest obstacle patch at most 0.15, 90th percentile detour at most 1.6. The turned-down barrier maps had 2.27 and 2.91, others of the same kind 2.28 to 2.94, maps with scattered obstacles 1.12 to 1.47. A first run limited the median detour to 1.35 instead; it let through bands off to one side of the map, which few pairs cross (PalouseHills `r2240_c3040`: median 1.04, 90th percentile 1.76), and with picks ranked by bending share, half the picks had a 90th percentile over 1.8. The user named the maps, not the numbers |
| S12 | Picking (11-18) | Obstacle maps by the share of routes more than 10 % longer than straight, most first (routes have to go round something often, while the detour limit keeps them from going far round). Open maps (the user asked for maps like PalouseHills) by hill, most first: height range after taking off the best-fitting plane, on every 8th cell, so a steady tilt does not count as hill. Open maps need 1.5 m of hill and come after the obstacle maps, at most 2 per place |
| S13 | Names (11-18) | Candidates are named by their window's top-left cell, not their rank, so the first 110 (`<place>_01` and so on, used by the VLM trials) are not written over and a window keeps its name when the limits change |
| S14 | Reusing measures (11-18) | The region and route measures of each window are saved in `scan.json` with a hash of the labels' settings and `seed`, `window_cells`, `stride_cells`, `n_pairs`, `n_sources`, `min_separation_frac`, `bend_detour`. While it matches, a window is not measured again, so the limits can be tuned in seconds |

Added config: the `scan.*` section; `configs/kart.yaml` (1/40, for generator sites) and `configs/kart_tenth.yaml` (1/10, for the 1 m sites). Sites fetched on 2026-11-16, each 2048 m square, 2049 samples a side: `UCSD` (32.8790, -117.2330), `BorregoBadlands` (33.3050, -116.2310), `AlgodonesDunes` (32.9500, -115.1200).

## A batch of places and the gallery (2026-11-16, `scripts/build_places.py`, `gallery.py`)

The user asked for about 12 more places to be chosen, downloaded and rendered while away, to inspect later.

| # | Topic | Choice |
| --- | --- | --- |
| P1 | Which places | A list of 18 in `scripts/build_places.py`, picked for different kinds of ground (sandstone, lava, loess, karst, dunes, city streets and so on). The positions are rough hints written from memory, not checked against a map; the aim step moves each square |
| P2 | Aim | Within a 5120 m coarse square (4 m samples) round the hint, the 2048 m square whose share of ground steeper than 15 degrees is nearest 12 %. The 12 % comes from the three places scanned first (UCSD, dunes, badlands: about 12 % steeper than 20 degrees at 1 m) |
| P3 | Skips | No source as fine as 1 m at the hint (the service's catalogue, `LowPS` of primary rasters); or under 2 % or over 45 % of the 1 m square steeper than 20 degrees |
| P4 | Service errors | The USGS service returned 502 and timed out on and off on the day. A request is tried 3 times; a place that still fails is tried again on a later pass over the list (10 passes, 5 minutes apart) |
| P5 | Scale | 1/10 for every place (`configs/kart_tenth.yaml`). The user has not confirmed it |
| P6 | Order | The script stops at 12 scanned places, so places late in the list may never be fetched |

## The VLM's cost as a function (2026-11-17, `vlm.py`)

The user ruled the 16 x 16 grid answer wrong and asked for a prompt that has the model write the cost as a function, from a given library of simple functions, using only the two images. The prompt must say that a flat hilltop can be cheap after a costly climb, and must state the robot's length. No agent was run.

| # | Topic | Choice |
| --- | --- | --- |
| F1 | Inputs to the function | The position, plus slope, height and clearance at that point, which the pipeline measures from the same ground the height image shows. The model still sees only the two images. Several of the user's library rows need such inputs: a safe slope (ReLU), a large slope penalty (quadratic), obstacle distance (exponential), clearance (inverse distance). Whether to keep slope and clearance is open (progress.md, Q4) |
| F2 | Frame | Metres from the north-west corner, x east and y south: the frame of `slope_x` and `slope_y`. The images' grid is labelled in metres to match, replacing the letters and numbers |
| F3 | How terms combine | `clamp(base + Σ weight · f · g · …, 0, 1)`. A sum of weighted terms, each optionally confined by a product with more functions (`times`). Negative weights are allowed. The final clamp keeps the cost in 0 to 1, which `FileSemantics` requires. It also serves as the library's "clamping" row |
| F4 | Overlapping rows of the library | Logistic and sigmoid are one function, and both names are accepted. ReLU is the penalty above a value, hinge the penalty below one. Tanh rises from `at` and levels off at 1, so it differs from logistic. Clamp is a ramp from 0 at `lo` to 1 at `hi`. Step is 1 on an interval, either end open. Piecewise is straight lines through points, flat beyond the ends. Gaussian is both a shape on the map and a band of one input's values |
| F5 | Parameters | Named in the prompt's table, which is generated from the library in the code. Unknown keys, missing or non-finite numbers, and scales at or below 0 are errors naming the term, so a typo is never silently ignored. At most 100 functions in all, counting those under `times`, and any function may be used many times (the user asked for both, 11-17). A Gaussian mixture counts as one function |
| F6 | Between cells | `cost_at` interpolates slope, height and clearance bilinearly between cell centres and holds the edge values beyond them. The planner's raster is the function at cell centres |
| F7 | Unknown ground | Height takes the lowest value, slope 0, clearance 0. Those cells are obstacles, which the planner never enters |
| F8 | Robot length | 0.7 m, `kart.length_m` (provisional). The width stated beside it, 0.43 m, is the Jackal's from the lab config and is the one the obstacle map uses. The two numbers come from different robots until the kart's own limits are known (progress.md, Q6) |
| F9 | Older results | `data/vlm/` keeps the grid answers as they were. The new results go to `data/vlm_function/`, so nothing there is overwritten. `compare_stats` reads both from `cost_vlm.npy`, and reads a function answer's count from `reply.txt` |
| F10 | What is written | The user asked for no JSON file of the function, and for the cost as a picture in an HTML page. The function stays only in `reply.txt`, the answer as received. The picture has one pixel per 0.05 m cell (640 x 640 for a 32 m map), the resolution of the terrain inputs. `vlm_result.html` embeds its images, so it opens from disk alone. `cost_vlm.npy` is still written, since the planner reads a cost raster |
| F12 | The terms page | The user asked to see how each function is used and how they stack up, then to put it on the result page. `vlm_result.html` sums the terms in the browser from values embedded at 0.1 m (0.2 m past 24 terms, so the file stays near 3 MB), so the readout is a 0.1 m block mean, not the exact value at a point. "Flat" is free ground under 5°, "steep" 8° and over. A term's map is scaled to its own largest value, so small terms stay visible; the bars of means share one scale, so terms can be compared |
| F13 | Which windows | The user asked for 3 to 4 windows per place, to look at the cost maps. From each place's current picks: the two most cluttered (the scan's order, by detour), the remaining cluttered one with most relief, and one open window when there is one. 81 windows from 21 places (`data/vlm_function/selection.txt`). Not the choice of the 10 sites |
| F11 | The model | The key in `.env` is an OpenAI key, so the call goes to OpenAI, not to Claude as in the grid trials. `gpt-5.5-2026-04-23`: the newest model the key lists with a dated snapshot. The pro models were left out as slower and costlier, and the `gpt-5.6` names have no dated snapshot. Chat Completions, both images at high detail, the model's own reasoning effort, up to 32000 output tokens |
