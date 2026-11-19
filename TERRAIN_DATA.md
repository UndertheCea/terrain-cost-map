# Terrain data: how a place becomes training maps

Written 2026-11-17; step 6 updated the same day for the cost function; section 5 rewritten 2026-11-18 for the new window limits (obstacle maps and open maps). This page explains the pipeline, the scale, the kart's rules and the settings (hyperparameters). The design behind it is in [progress.md](progress.md); the code is in [implementation.md](implementation.md), sections 7.13 to 7.17. The figures are drawn by `scripts/make_terrain_figures.py` into `docs/terrain_data/`.

## 1. The whole pipeline

```mermaid
flowchart TD
    G["1. Elevation data<br/>USGS 1 m bare-earth elevation of a real place, 2 km square"] --> A["2. Scaling<br/>Shrunk to 1/10 (provisional), height and distance alike;<br/>grid of 0.05 m cells, the kart map's resolution"]
    A --> T["3. Classified height map<br/>Ground, a label per cell, obstacle map, obstacle field<br/>(the kart's rules)"]
    T --> SC["3b. Scan<br/>Rank every 32 m window of the place;<br/>cut the best out as candidate maps:<br/>up to 6 with obstacles, 2 open"]
    SC --> V3["4. Look<br/>Gallery and 3D view of height, labels, clearance"]
    V3 --> S["5. Choose 10 sites"]
    S --> V["6. VLM cost function<br/>One per site, once: cost(x, y) from a library of simple functions;<br/>evaluated on the map's cells for the planner"]
    V --> Q["7. Queries and routes<br/>100 start and goal pairs per site; weighted A*, smoothed"]
    T --> Q
    Q --> D["8. Dataset<br/>1000 samples"]
    D --> M["9. Diffusion model<br/>Trained once"]
    M --> E["10. Evaluation"]
```

| Step | What happens | State |
| --- | --- | --- |
| 1, 2 | A 2 km square of 1 m elevation is fetched, aimed at mixed ground, then shrunk and resampled to one grid. The 1/10 shrink is provisional | Built (`fetch_3dep.py`, `build_places.py`, `site.py`, `align.py`). 20 places fetched |
| 3 | The kart's rules label every cell and give the obstacle map | Built (`terrain.py`) |
| 3b | The whole place is classified, every 32 m window measured, and up to 6 obstacle maps and 2 open maps picked as candidate maps | Built (`scan.py`). 154 candidate maps (123 obstacle, 31 open) |
| 4 | A 3D page and picture per candidate, and one gallery page of them all | Built (`view3d.py`, `gallery.py`) |
| 5 | Pick 10 sites | Next: by eye from the gallery |
| 6 | The VLM writes a cost function for each site | Started: an OpenAI vision model (`scripts/run_vlm.py`, the key in `.env`) sees a height image and an obstacle image and writes cost(x, y) from a library of simple functions, at most 100. The cost is drawn as a picture in `vlm_result.html`. Called once so far, on UCSD 4 (`data/vlm_function/UCSD_04/`). The first prompt's 16 x 16 grids for 7 maps are in `data/vlm/`; that form is replaced |
| 7 | Queries, weighted A*, smoothing | Planner and smoothing built; they still read the old blocked mask and must be switched to the new maps |
| 8 | Dataset index and loader | Built for the old inputs; the sample layout changes |
| 9, 10 | Model and evaluation | Not started |

The model's inputs are the classified height map (ground height and label), the obstacle map, a start and a goal. Its output is a smooth path. The VLM's cost function, evaluated on the map's cells, is used only to plan the training routes; it is never a model input.

This page covers steps 1 to 4, the part that turns a place into maps. Sections 2 to 6 follow it step by step.

## 2. How a place becomes candidate maps

```mermaid
flowchart LR
    U["USGS 3DEP<br/>1 m bare-earth elevation"] -->|"scripts/fetch_3dep.py<br/>(aimed at mixed ground)"| S["sites/&lt;Place&gt;/<br/>dem.tif, dem.json<br/>2048 m x 2048 m real"]
    S -->|"terrainpath.scan<br/>shrink to 1/10, 5 cm cells,<br/>the kart's rules"| C["Labels for the whole place<br/>205 m x 205 m at kart scale"]
    C -->|"rank every 32 m window,<br/>pick up to 6 obstacle maps<br/>and 2 open maps"| K["Candidate maps<br/>one 32 m map each:<br/>ground, labels, obstacles,<br/>3D page and picture"]
    K -->|"terrainpath.gallery"| G["Gallery<br/>every place and candidate"]
```

In words:

1. **Fetch.** A 2048 m square of 1 m bare-earth elevation is downloaded. The fetch first looks over a 5 km square at coarse resolution and cuts the 2 km square where about 12 % of the ground is steeper than 15 degrees, so the place has mixed ground, not a flat plain.
2. **Shrink and classify.** The square is shrunk to 1/10 and resampled to 5 cm cells, which makes a 4096 x 4096 grid. The kart's rules (section 4) label every cell.
3. **Scan.** A 32 m window (640 x 640 cells) is slid over the place in 8 m steps and measured (section 5).
4. **Pick.** Windows that pass are ranked and up to 6 obstacle maps and 2 open maps per place are cut out as candidate maps. Each gets its ground, labels, obstacle map and a 3D page.
5. **Look.** The gallery shows every candidate, and the 10 sites for the dataset are chosen by eye.

`scripts/build_places.py` runs the first four steps for a list of places and then writes the gallery.

## 3. Scale

The terrain is shrunk; the kart is not. Real terrain is made smaller so that its features are the size of things the kart meets, and the kart then drives on a miniature of the real place. Height is shrunk by the same factor as distance, so every slope keeps its real angle.

![Same 32 m map, three scales](docs/terrain_data/scale_footprint.png)

A candidate map is always 640 x 640 cells of 5 cm, which is 32 m. At 1/10 it is made from 320 m of real ground. In the picture, (b) shows the map with the kart drawn at its real size, and (c) shows the kart one cell (one pixel) at a time.

| | Real ground | At kart scale (1/10) | Grid cells (5 cm) |
| --- | --- | --- | --- |
| One place | 2048 m | 205 m | 4096 |
| One candidate map | 320 m | 32 m | 640 |
| One elevation sample | 1 m | 10 cm | 2 |
| The kart (not shrunk) | | 0.43 m wide, about 0.7 m long | 8.6 wide, about 14 long |
| A step the kart cannot climb | 0.6 m | 6 cm | 1.2 |
| Steepest slope it drives | 20 degrees | 20 degrees | |

So the kart is 8.6 cells wide on a map where one elevation sample is 2 cells. Put the other way round, the kart on the miniature behaves as a 4.3 m vehicle would on the real place. The kart's length of 0.7 m is the rough 40 x 70 cm figure from the decision log; the rules use only the 0.43 m width.

### Why 1/10

The same spot of the campus as a 32 m map at real size (top) and at 1/10 (bottom):

![Same spot, two scales](docs/terrain_data/scale_same_spot.png)

| Scale | Real ground in the map | Traversable | Step | Slope | Kart's centre fits | Of that, connected |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (real size) | 32 m | 77 % | 16 % | 7 % | 74 % | 70 % |
| 1/10 | 320 m | 87 % | 10 % | 3 % | 77 % | 99 % |

- **Real size:** the map holds one embankment that cuts it in two, and the 1 m samples are 20 cells apart, so every shape is a smooth blob.
- **1/10:** the map holds a whole feature with several ways round it, so routes have something to choose between.
- The scale is provisional.

Two limits on the choice:

- **The cell size is fixed at 5 cm.** The kart's rules only mean what they say at that size. The step rule looks 2 cells out, which is 10 cm at 5 cm cells, but 40 cm at 20 cm cells, where smooth ground steeper than 6 degrees then reads as a step (83 % of one test crop did).
- **Height must shrink as much as distance.** Shrinking height more flattens the ground: height at 1/80 with distance at 1/40 left 1 % of obstacles.

## 4. The kart's rules

The rules are the lab navigation stack's (`erl_gpu_maps/reach.py`), written again in numpy in `terrainpath/terrain.py`. The limits come from the stack's robot config, which is the Jackal's, not the kart's own.

![The kart's rules](docs/terrain_data/kart_rules.png)

| Label | Rule |
| --- | --- |
| traversable | Ground with none of the hazards below |
| step | Within 2 cells (10 cm) the median ground changes by more than 6 cm |
| slope | The plane fitted to the ground within 0.333 m is steeper than 20 degrees |
| unknown | No height there |

Steps, slopes and unknown cells are obstacles. Every cell then gets its distance to the nearest obstacle (the field, capped at 2.5 m). The planner plans for the kart's centre point, and the centre fits where that distance is at least half the kart's width, 0.215 m. A good candidate has most of its area where the centre fits, in one connected region, with obstacles in the way of straight lines so that routes have to bend.

The kart's stack has more labels (raised surfaces, low ground, several levels in one cell, ground it already drove). A height grid has one height per cell and no track, so these are not made here.

## 5. Finding good windows

The scan slides a 32 m window over the whole place, 8 m at a time, so neighbouring windows overlap by 75 %. For UCSD that is 22 x 22 = 484 windows. The left picture shows how much of each window the kart's centre fits on; the right shows how the windows are laid out.

![Windows over UCSD](docs/terrain_data/scan_windows.png)

Since 11-18 two kinds of window are kept: **obstacle maps**, with things to drive round, and **open maps**, almost all traversable, where only the shape of the ground decides the route (valley or over the hill). Every window gets these measures:

| Measure | What it is |
| --- | --- |
| Free share | Where the kart's centre fits |
| Obstacle share | Cells that are step, slope or raised |
| Largest patch | The largest single connected patch of obstacle cells, as a share of the window |
| Hill | The window's height range once its overall tilt is taken off: how much hill and valley it holds, not how much it leans |
| Detour | For 320 random start and goal pairs at least 40 % of the window apart, from 16 starts: the shortest route through free ground over the straight distance. 1 is a clear straight route. Kept as the median, the 90th percentile (one route in ten is longer than this), and the share of routes that bend (more than 10 % longer than straight) |

Every window needs no unknown cells and at least 90 % of its free ground in one connected region. Beyond that:

| | Obstacle map | Open map |
| --- | --- | --- |
| Obstacles | Over 2 %, with the kart's centre fitting on at least 70 % | At most 2 % |
| Largest patch | At most 15 % of the window (about 12 m by 12 m): no solid block covering much of the map | |
| Detour, 90th percentile | At most 1.6: no wall, ditch or band of steps across the map that routes must go far round, even one with a gap | |
| Hill | | At least 1.5 m at kart scale (15 m of real ground) |
| Ranking | Most routes that bend first | Most hill first |
| Kept per place | Up to 6 | Up to 2 more |

No kept window overlaps one kept before it.

The limits come from the first 110 candidates and the ones the user turned down on 11-18. CarrollCanyon 01 (a pit below a wall of slope, 57 % free), SunsetCrater 04 (one block of 29 % of the map), TwinPeaksSF 01, FontsPointBadlands 05 and all of AlabamaHills (50 to 63 % free) fall below the 70 % floor or over the patch limit. CarrollCanyon 06 and LoessHills 05 each have a wall or double ditch from edge to edge with one narrow gap; their 90th percentile detour is 2.27 and 2.91. UCSD 06, AmboyCrater 04, WhiteSands 06, DrumhellerChannels 06 and MimaMounds 04 have long bands of the same kind (2.28 to 2.94) and are turned down too. Maps with scattered obstacles score 1.12 to 1.47 (UCSD 04, KettleMoraine 02, FontsPointBadlands 04, AmboyCrater 02, TwinPeaksSF 02, MoabSlickrock 01, UCSD 02). The median was tried first and is not enough: a band off to one side is crossed by few pairs, so the median stays low. PalouseHills `r2240_c3040` has a slope band across three quarters of the map. Its median detour was 1.04 and its 90th percentile 1.76, and a route from one side to the other at the band's closed end is 3.65 times the straight line. The 1.6 limit turns it down.

A candidate is named after its window's top-left cell, `<place>_r<row>_c<col>`, so a window keeps its name if the limits change. The first 110 candidates, from the old limits (free share 50 to 85 %, picked by most straight lines blocked), keep their old names `<place>_01` to `_06` and stay on disk because the VLM trials use them, but the gallery no longer lists them.

## 6. Hyperparameters

Values for the 1/10 runs: `configs/default.yaml` with `configs/kart_tenth.yaml` on top. "Lab stack" means the value comes from the lab navigation code; "provisional" means a first guess to tune. The last column says what changes if the value moves.

### Scale and grid

| Key | Value | Meaning | Source | If you change it |
| --- | --- | --- | --- | --- |
| `scale.xy` | 0.1 | Shrink of distance | Provisional | Smaller: a map covers more real ground and hazards get smaller. Larger: a map covers less ground, and at 1 holds one feature |
| `scale.z` | 0.1 | Shrink of height | Provisional | Keep equal to `scale.xy` so slopes keep their angle. Smaller than `scale.xy` flattens the ground and removes obstacles |
| `grid.cell_size_m` | 0.05 | Cell side at kart scale | Lab stack | Do not change: the step rule's reach (2 cells) assumes it |
| `scan.window_cells` | 640 | One candidate map: 32 m | Provisional, near the kart's own 30 m map | Larger: bigger maps with more room for routes, but fewer windows per place |

### The kart's rules (`terrain.*`)

| Key | Value | Meaning | Source | If you change it |
| --- | --- | --- | --- | --- |
| `robot_width_m` | 0.43 | The centre fits where the field is at least half this | Lab stack (Jackal) | Wider: less free ground, more blocked gaps |
| `max_step_m` | 0.06 | Height change the kart cannot drive over | Lab stack | Smaller: more step cells. Larger: fewer |
| `max_slope_rad` | 0.35 (20 degrees) | Steepest ground it drives | Lab stack | Smaller: more slope cells |
| `ground_window_m` | 0.333 (7 cells) | Radius of the ground median and the slope plane | Lab stack | Larger: smoother ground, fewer small steps, blurrier slopes |
| `step_cells` | 2 | How many cells around the step rule looks | Lab stack | Larger: smooth slopes start to read as steps |
| `field_cap_m` | 2.5 | Largest value of the obstacle field | Lab stack | Only changes how far the field is measured |
| `block_rows` | 64 | Rows worked at once | | Memory only; results do not change |

The older `kart.*` section (0.4 m by 0.7 m, 20 degrees, 8 cm step) belongs to the earlier planner and is not used by these maps. If the kart has its own limits, they go in the `terrain` section and the maps are rebuilt in seconds per site.

### Finding windows (`scan.*`)

| Key | Value | Meaning | Source | If you change it |
| --- | --- | --- | --- | --- |
| `stride_cells` | 160 (8 m) | Step between windows | Provisional | Smaller: more, nearly identical windows, slower. Larger: may miss good spots |
| `free_share_min`, `free_share_max` | 0.7, 1.0 | An obstacle map has the kart's centre fitting on this share of it | Provisional; 0.5 and 0.85 until 11-18 | Lower floor: more cluttered maps |
| `min_connected_share` | 0.9 | 90 % of the free ground is one region | Provisional | Lower: allows maps whose start and goal cannot be joined |
| `max_unknown_share` | 0 | No ground may be unknown | | |
| `max_patch_share` | 0.15 | An obstacle map's largest single obstacle patch, as a share of the map | Provisional, 11-18 | Larger: allows a solid block such as a hillside or a pit wall |
| `max_detour_p90` | 1.6 | An obstacle map's 90th percentile of route length over straight length | Provisional, 11-18 | Larger: allows walls and ditches that cut the map, with one gap |
| `bend_detour` | 1.1 | A route "bends" when it is 10 % longer than straight; obstacle maps are ranked by the share that bend | Provisional | Only changes the order |
| `n_pairs`, `n_sources` | 320, 16 | Random start and goal pairs per window, from this many starts | Provisional | More: steadier measures, slower (about 3 minutes per place now). Saved in `scan.json` and reused while these and the labels stay the same, so changing only a limit takes seconds |
| `min_separation_frac` | 0.4 | A pair is at least 40 % of the window apart | Provisional | Larger: only long routes are counted |
| `top_k` | 6 | Obstacle maps picked per place, none overlapping | Provisional | More: more candidates to look at |
| `open_obstacle_max` | 0.02 | An open map has at most this share of obstacle cells | Provisional, 11-18 | Larger: open maps with a few obstacles |
| `open_min_hill_m` | 1.5 | An open map has at least this much hill once its tilt is taken off (kart scale) | Provisional, 11-18 | Smaller: flatter open maps qualify |
| `open_top_k` | 2 | Open maps picked per place, after the obstacle maps | Provisional, 11-18 | 0 turns open maps off |
| `tile_cells`, `workers` | 1280, 3 | The place is classified in tiles, 3 at once | | Speed only |
| `preview_stride` | 8 | Cells per pixel of the overview | | Picture only |

### Fetching places (`scripts/fetch_3dep.py`, `scripts/build_places.py`)

| Name | Value | Meaning |
| --- | --- | --- |
| side, pixel | 2048 m, 1 m | Size and resolution of each place |
| `AIM_FACTOR`, `AIM_PIXEL_M` | 2.5, 4 m | The aim step looks over a 5 km square at 4 m |
| `AIM_SLOPE_DEG`, `AIM_TARGET_SHARE` | 15 degrees, 12 % | It cuts the square where this share of the coarse ground is steeper than this |
| `MAX_RESOLUTION_M` | 1.5 m | A place without data this fine is skipped |
| `MIN_STEEP`, `MAX_STEEP` | 2 %, 45 % | A place with less or more of its 1 m ground steeper than 20 degrees is skipped |
| `RETRIES`, passes, wait | 3, 10, 5 min | Retries per request, and passes over the list while the service fails |

## 7. Commands

Run from the project folder.

Fetch one more place, aimed at mixed ground near the given point:

```bash
uv run python scripts/fetch_3dep.py MyPlace 32.88 -117.23 --aim
```

Scan it and build its candidates:

```bash
uv run python -m terrainpath.scan MyPlace --override configs/kart_tenth.yaml
```

Pick again on every place already scanned, after changing a `scan.*` limit, and rebuild the gallery (the labels and the window measures are reused, so only the new candidates take time; changing `n_pairs`, `n_sources`, `min_separation_frac` or `bend_detour` measures again, about 3 minutes per place):

```bash
uv run python -m terrainpath.scan --all --override configs/kart_tenth.yaml --gallery
```

Rebuild the gallery:

```bash
uv run python -m terrainpath.gallery --override configs/kart_tenth.yaml
```

Run the whole list of places (skips what is done):

```bash
uv run python scripts/build_places.py --want 12
```

Make the two images and the prompt for the VLM (step 6), then read its reply back. The prompt states the robot's length from `kart.length_m` (0.7 m, provisional); `--length-m` changes it. `--given-dir` writes the prompt with the neutral folder the agent will find the images in.

```bash
uv run python -m terrainpath.vlm inputs data/kart10/candidates/UCSD_04/UCSD data/vlm_function/UCSD_04
```

```bash
uv run python -m terrainpath.vlm ingest data/kart10/candidates/UCSD_04/UCSD data/vlm_function/UCSD_04 reply.txt
```

Or do both through the OpenAI API in one go (the key is read from `.env`; the result page, `vlm_result.html`, also shows how the terms stack up):

```bash
uv run python scripts/run_vlm.py data/kart10/candidates/UCSD_04/UCSD data/vlm_function/UCSD_04
```

Run it on 3 to 4 windows of every scanned place (the two most cluttered, the one with most relief, one open window), 4 at a time, skipping finished ones, then write the gallery `data/vlm_function/index.html` (`--dry-run` only prints the choice):

```bash
uv run python scripts/run_vlm_batch.py
```

Test the planner on every VLM cost map: 10 random queries per site, each planned with the raw VLM cost, the raw cost with obstacles blocked, 1 + 4 · VLM with obstacles blocked, and the same with a 0.215 m margin. Writes `astar_batch.png` in each site's folder, plus `data/vlm_function/astar_tests.csv` and `astar_tests.html`:

```bash
uv run python scripts/astar_tests.py
```

A page to drag start and goal on one site and see the routes (`data/vlm_function/<site>/route_explorer.html`, about 6 MB each):

```bash
uv run python scripts/route_explorer.py UCSD_04
```

Redraw the figures on this page:

```bash
uv run python scripts/make_terrain_figures.py
```
