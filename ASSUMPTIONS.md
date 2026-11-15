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
