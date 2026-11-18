# Terrain Traversal Path Diffusion: Roadmap and Design Decisions

Revision 13 · 2026-11-17 · First API call: gpt-5.5 wrote UCSD 4's cost with 16 functions in 43 s; step 6 now draws the cost as a picture in an HTML page, with no JSON file of the function; any function may be reused, up to 100 per map. Revision 12 (11-17): The VLM now answers with a cost function built from a library of simple functions, not a 16 x 16 grid; the prompt says a flat hilltop is cheap after a costly climb. Revision 11 (11-17): Window selection leans towards cluttered windows and leaves out open ones; new questions on open maps (Q11) and valley or hill (Q12). Revision 10 (11-17): VLM trials on seven kinds of ground, the ratings mostly copy the obstacle map. Revision 9 (11-17) made Claude the VLM: a fresh Opus agent rates each map from a height image and an obstacle image. Revision 8 (11-17) added the scan step and the scale to the chart, after 20 places were scanned overnight. Revision 7 (11-16) moved sites to 1 m elevation data in the USA, UCSD among them. Revision 6 (11-16) was the redesign after the meeting with the instructor: the loop of revisions 3 to 5 is dropped.

Implementation instructions for the building blocks are in [implementation.md](implementation.md). Its section 0 says which parts still apply.

## Summary

The plan is now a one-way pipeline. Each site is turned into a classified height map with the kart's own traversability rules, a VLM gives one cost map per site, weighted A* plans routes on it, and a diffusion model is trained once on those routes.

- **Model inputs:** a classified height map and an obstacle map, with a start and a goal. There is no bird's-eye image any more.
- **Obstacle map:** made the way the lab's navigation stack makes it on the real kart (`erl_gpu_maps`: `reach.py`, with `terrain_cuda.py` as its CUDA kernels).
- **VLM:** outside the training loop. It writes one cost function for each of 10 sites, once. The function can be evaluated at any point; the planner reads it on the map's cells.
- **Dataset:** 10 sites, 100 start and goal pairs each, 1000 samples in total.
- **Sites:** places in the USA with 1 m elevation data, the UCSD campus among them. The generator's Joshimath sample was the first test only.
- **Order of work:** first make and look at the classified height map (done), then choose the 10 sites (started: 20 places scanned, 110 candidate maps, see "Choosing the 10 sites").

## What changed on 11-16

| Topic | Revisions 3 to 5 | Now |
| --- | --- | --- |
| Learning scheme | A loop: the model proposes, the VLM scores, the cost map updates, the model retrains | One pass: the VLM gives a cost map per site, routes are planned, the model trains once |
| Model inputs | Height map, obstacle map, bird's-eye colour image | Classified height map and obstacle map. No bird's-eye image |
| Obstacle map | Slope and step thresholds on 0.2 m cells | The kart's rules from `erl_gpu_maps` on 0.05 m cells |
| What the VLM does | Scores patches of ground, many times, over several rounds | Gives one cost map per site, directly |
| Dataset | Many tiles per site, about 40 queries per tile, renewed every round | 10 sites, 100 start and goal pairs per site, 1000 samples, fixed |
| Sites | Chosen for trails and relief | Chosen after looking at each candidate's traversability in 3D |

## How the pipeline works

```mermaid
flowchart TD
    G["1. Elevation data<br/>USGS 1 m bare-earth elevation of a real place, 2 km square"] --> A["2. Scaling<br/>Shrunk to 1/10 (provisional), height and distance alike;<br/>grid of 0.05 m cells, the kart map's resolution"]
    A --> T["3. Classified height map<br/>Ground, a label per cell, obstacle map, obstacle field<br/>(the kart's rules)"]
    T --> SC["3b. Scan<br/>Rank every 32 m window of the place;<br/>cut the best out as candidate maps"]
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
| 1, 2 | A 2 km square of 1 m elevation is fetched, aimed at mixed ground, then shrunk and resampled to one grid. The 1/10 shrink is provisional (Q5) | Built (`scripts/fetch_3dep.py`, `scripts/build_places.py`, `site.py`, `align.py`). 20 places fetched |
| 3 | The kart's rules label every cell and give the obstacle map | Built 11-16 (`terrain.py`) |
| 3b | The whole place is classified, every 32 m window measured, and up to 6 picked and built as candidate maps | Built 11-16 (`scan.py`). 110 candidate maps from 20 places |
| 4 | A 3D page and a PNG per candidate, and one gallery page of them all (`data/kart10/index.html`) | Built 11-16 (`view3d.py`, `gallery.py`) |
| 5 | Pick 10 sites | Next: by eye from the gallery |
| 6 | The VLM writes a cost function for each site | Started 11-17 (`vlm.py`, `scripts/run_vlm.py`). An OpenAI vision model through the API sees a height image and an obstacle image and writes cost(x, y) from a library of simple functions of the position, slope, height and clearance, at most 100 of them. The cost is drawn as a picture in an HTML page. First call made on UCSD 4 (`data/vlm_function/UCSD_04/`); the other six trial maps not yet. The first prompt's 16 x 16 grids are in `data/vlm/`; that form is replaced |
| 7 | Queries, weighted A*, smoothing | Planner and smoothing built; they still read the old blocked mask and must be switched to the new maps |
| 8 | Dataset index and loader | Built for the old inputs; the sample layout changes |
| 9, 10 | Model and evaluation | Not started |

## The classified height map

A site's classified height map is a ground height, a label and an obstacle distance per cell, made by the same rules the kart's navigation uses on its own map.

The rules come from the lab's `erl_sdf_navigation` repository (private; `ros/erl_gpu_maps/erl_gpu_maps/reach.py` at commit `d91eeee`, read 2026-11-16). They are written again in numpy in `terrainpath/terrain.py`, since that code needs a GPU, a 3D map and the robot's track, and the pipeline here has a height grid and may not use PyTorch.

| Rule | What it does | In `terrain.py` |
| --- | --- | --- |
| Ground | Each cell's height becomes the median within 0.333 m, so single-cell noise does not make steps | Yes |
| Step | A cell is a step where a cell within 2 cells differs by more than 6 cm | Yes |
| Slope | A plane is fitted to the ground within 0.333 m, robustly (three passes, each dropping cells far from the last plane). Steeper than 0.35 rad (20 degrees) is a slope | Yes |
| Gap | Unknown cells between two grounds more than 6 cm apart, narrower than the robot, are a step | Yes |
| Field | Distance from each cell to the nearest obstacle cell, capped at 2.5 m. The robot's centre fits where it is at least half the robot's width | Yes |
| Reach | Ground is what the robot reaches from where it has been by steps under 6 cm | As a helper for one start cell (`reached`); the kart floods from its track |
| Raised, low | Surfaces above or below the ground: walls, poles, drops | No. A height grid has one height per cell. The label codes are kept for real kart maps |
| Layers | Several ground levels in one cell: a bridge over a road | No, for the same reason |
| Driven | Nothing is a hazard where the robot already drove | No. There is no track |

The limits are the navigation stack's own (`erl_ground_nav/config/jackal.yaml`): robot width 0.43 m, step 0.06 m, slope 0.35 rad. That file is the Jackal's. If the kart has its own limits, they go in the `terrain` section of the config.

Files written per site under `data/<site>/`:

| File | Content |
| --- | --- |
| `ground.npy` | Median ground height in metres; NaN where unknown |
| `label.npy` | 0 unknown, 1 traversable, 2 step, 3 slope, 4 raised, 5 low |
| `obstacle.npy` | True for step, slope, raised, low and unknown cells. The model's obstacle input |
| `field.npy` | Distance to the nearest obstacle cell in metres |
| `slope_x.npy`, `slope_y.npy` | The fitted plane's rise per metre east and south |
| `view3d.html`, `terrain_3d.png` | The 3D page and a still image of it |

## Findings from the first classified map (11-16)

The rules were run on the Joshimath dev crop (1280 m of real ground) at several scales.

| Scale | Cell | Map side | Cells | Traversable | Step | Slope | Kart's centre fits | Of that, connected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1/4 | 0.2 m | 320 m | 1600 x 1600 | 17 % | 83 % | 0 % | 16 % | 37 % |
| 1/4 | 0.05 m | 80 m (centre of the crop) | 1600 x 1600 | 88 % | 3 % | 9 % | 87 % | 100 % |
| 1/20 | 0.05 m | 64 m | 1280 x 1280 | 79 % | 11 % | 11 % | 74 % | 98 % |
| 1/40 | 0.05 m | 32 m | 640 x 640 | 80 % | 11 % | 9 % | 71 % | 98 % |
| 1/40, height 1/80 | 0.05 m | 32 m | 640 x 640 | 99 % | 0.4 % | 0.8 % | 98 % | 100 % |

**The kart's rules only mean what they say at the kart's cell size.** The step rule compares cells up to 2 cells apart. At 0.05 m that is 0.14 m at most, so smooth ground has to be steeper than 23 degrees before it reads as a step, and the 20 degree slope rule governs. At the old 0.2 m cells the same rule reaches 0.57 m and marks smooth ground steeper than 6 degrees: 83 % of the crop. The grid has to be 0.05 m.

**At 0.05 m cells a site is small, so the terrain has to shrink much more than 1/4.** The kart's own map is 30 m by 30 m (600 by 600 cells). A 512 or 640 cell map is 26 to 32 m. At 1/4 scale that covers about 120 m of real ground, which is 4 samples of the 30 m elevation data: a tilted plane with nothing to route around. At 1/40 the 1280 m crop becomes a 32 m map with hazard patches 1 to 3 m across and one connected free region, which is the first setting where routes have something to avoid.

**Generator terrain only has one kind of hazard.** The elevation data is smooth, so every obstacle is steep ground. Cells over 20 degrees are slopes, and the steepest (over 23 to 31 degrees, by direction) are steps, so steps always sit inside slopes. There are no curbs, walls, rocks or holes. Real kart maps will have them.

**Shrinking height more than distance removes the hazards.** Height at 1/80 with distance at 1/40 leaves 1 % of obstacles. Equal factors keep every slope as it was.

## Findings from the first three places (11-16)

Sites now come from the USGS 3D Elevation Program's bare-earth elevation at 1 m, fetched directly (`scripts/fetch_3dep.py`; public domain, no key). Each place is a 2048 m square. At 1/10 scale and 0.05 m cells that is a 205 m area of 4096 by 4096 cells, classified whole with the kart's rules in about 3.5 minutes, and a 32 m map is 320 m of real ground.

| Place | Terrain | Traversable | Step | Slope | Windows that pass, of 484 | Candidates built |
| --- | --- | --- | --- | --- | --- | --- |
| `UCSD` | Campus on a mesa, canyons, the I-5 cut | 88 % | 9 % | 3 % | 117 | 6 |
| `AlgodonesDunes` | Sand dunes | 89 % | 6 % | 5 % | 250 | 6 |
| `FontsPointBadlands` | Eroded badlands, gullies | 92 % | 6 % | 2 % | 143 | 6 |
| `BorregoBadlands` | Aimed too far north: the flat mesa above the badlands | 98 % | 1 % | 0.4 % | 3 | 1 |

**The three kinds of place give three kinds of hazard.** On the campus the obstacles are long thin lines: embankments, retaining edges, the edges of graded pads, with the canyons and the freeway cut as large blocked areas. In the dunes they are crescent slip faces, evenly spread, so half of all windows pass. In the badlands they are fine branching gullies. On all three the 1 m data gives real steps, not only steep smooth ground as the generator's did.

**A place has to be aimed.** The first badlands square landed on the flat ground above them and is 98 % open. Check the overview image before using a place.

**Bare earth has no buildings or trees.** On the campus a building leaves a flat or faceted pad, and the outline of the pad often shows as a thin line of steps. The map is the ground the buildings stand on, not the campus a kart would see (Q10).

**Scale, on one spot of the campus.** The same centre as a 32 m map at three scales:

| Scale | Real ground in the map | Traversable | Step | Slope | Kart's centre fits | Of that, connected |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (real size) | 32 m | 77 % | 16 % | 7 % | 74 % | 70 % |
| 1/4 | 128 m | 77 % | 15 % | 8 % | 67 % | 100 % |
| 1/10 | 320 m | 87 % | 10 % | 3 % | 77 % | 99 % |

At real size the map holds one embankment, which cuts it in two, and the 1 m samples are 20 cells apart, so every shape is a smooth blob. At 1/10 the map holds a whole feature with several ways round it. 1/10 is used for now; 1/4 is the alternative if the maps should stay closer to real size.

**The scan's "blocked share" does not separate the good windows.** At 1/10 nearly every straight line longer than 12.8 m crosses a hazard: 94 to 100 % in every picked window (63 to 80 % for lines of 6 to 13 m, 13 to 21 % for lines under 3 m). So the pick is close to arbitrary among the passing windows. Detour length from the planner would rank them better; until then, choose by eye from the overview.

**The scan leans towards cluttered windows and leaves out open ones (11-17, all 21 scanned places).** A window passes with free share from 50 to 85 %, and the picks are taken by most blocked lines first. That ranking leans only a little towards busy windows (blocked share against obstacle share, r = 0.32 median over places; picks have a median 15 % obstacle against 12 % for all passing windows), so the low floor is what lets heavy windows in. Picks run from 4 to 43 % obstacle cells, and in hilly places they sit near the floor: AlabamaHills 23 to 36 %, DeathValleyFan 22 to 43 %, CarrollCanyon 11 to 35 %. The 85 % ceiling removes every open window: PalouseHills has 0 passing of 484 (all are over 85 % free), though 234 of its windows have under 2 % obstacle and a median relief of 3.4 m at kart scale (up to 5.2 m). Raising the floor to 70 % still leaves 10 or more passing windows in every place that has picks now except BorregoBadlands (3). Open windows with real relief: PalouseHills, LoessHills (median 3.3 m), AlabamaHills (2.6 m), SunsetCrater and DeathValleyFan (up to 8.8 and 6.1 m) (Q11).

## VLM trials (11-17)

These trials used the first prompt, which asked for a 16 x 16 grid of ratings. That form is replaced by a cost function (next section), so the grids are a record of the first prompt, not cost maps to plan on.

Seven candidate maps from seven kinds of ground, each rated by its own fresh Claude Opus agent with the identical prompt and the two images. Each answered in 1 to 3 minutes with a valid 16 x 16 grid. Everything is under `data/vlm/<candidate>/`, with the prompt each agent was given in `prompt.md`; `data/vlm/comparison.png` shows all seven side by side.

| Map | Obstacles | Rating vs obstacle share (r) | Mean rating on obstacles | Mean on free ground | Free squares rated well above their obstacle share |
| --- | --- | --- | --- | --- | --- |
| UCSD 4, campus | 13 % | 0.84 | 0.58 | 0.23 | 9 |
| Algodones dunes 3 | 21 % | 0.90 | 0.79 | 0.30 | 6 |
| Font's Point badlands 1 | 21 % | 0.91 | 0.64 | 0.28 | 4 |
| Moab slickrock 3, sandstone | 18 % | 0.83 | 0.65 | 0.36 | 5 |
| Twin Peaks SF 2, city hills | 18 % | 0.89 | 0.66 | 0.28 | 5 |
| Craters of the Moon 4, lava | 23 % | 0.88 | 0.73 | 0.25 | 7 |
| Kettle Moraine 4, glacial | 20 % | 0.89 | 0.73 | 0.28 | 9 |

**On every kind of ground it mostly re-reads the obstacle map.** The ratings correlate 0.83 to 0.91 with each square's share of obstacle cells, and all seven notes say so in their first sentence. A cost that repeats the obstacle map adds little, since the planner already avoids obstacles and keeps the kart's margin.

**The height image adds a little, in a consistent way.** Besides the obstacle share, the agents raised three things: ground beside a steep band ("open ground next to a blocked edge got a small bump"), low ground cut off by banks that "may be a wet channel" (UCSD, dunes), and squares where most of a band is black with "only a few narrow white gaps" (lava). These are the judgments the cost map is meant to add, but they are a small part of each grid.

**The answers are well formed and the scale is used fully.** Ratings run from 0.05 to between 0.85 and 1.00 on every map, and squares are named correctly in the notes (they match the grid and the images).

Still to try: a prompt that says the obstacles are already handled and asks only for what the obstacle map does not show; the same map rated several times, to measure how much answers vary; and routes planned on this cost against routes on distance alone.

## The VLM's cost as a function (11-17)

The user ruled the grid answer wrong: a cost map should not be a table of numbers. The research goal is a continuous cost that can be evaluated at any position (x, y), built from a library of simple functions rather than one complicated formula or a high-resolution matrix. The prompt (`terrainpath/vlm.py`, `PROMPT`) now asks for that function. It has been called once, on UCSD 4 (findings below).

```text
cost(x, y) = clamp(base + sum over terms of weight * f(input) * g(input) * ..., 0, 1)
```

| Part | What it is |
| --- | --- |
| What the model sees | The same two images as before, but the grid is labelled in metres: x east along the top, y south down the left, from the north-west corner |
| What the prompt says about the robot | 0.43 m wide (the width the obstacle map uses) and 0.7 m long (`kart.length_m`, provisional) |
| What the prompt says about cost | Cost follows how hard the ground is to drive at each point, not how high it is. Steep ground is costly, but a hilltop, ridge or plateau is often flat, so the cost can drop suddenly at the brow. The shortest path need not be the best. Black cells are never driven on, so the function matters on white ground |
| A term | A weight (negative makes ground cheaper) times one function of one input, optionally multiplied by more functions under `times`, which confine it to an area or a band of height |
| Inputs | The position, for shapes placed on the map; x or y alone; slope in degrees, height above the lowest point and clearance to the nearest black cell, which the pipeline measures from the same ground the image shows |
| The library | The user's list of 18: Gaussian (a shape on the map, or a band of one input), Gaussian mixture, anisotropic RBF, exponential, inverse distance, logistic (sigmoid is the same), ReLU, hinge, softplus, tanh, step, clamp, quadratic, power, absolute value, logarithmic, piecewise. The exact formulas are in implementation.md, section 7.18 |
| How many functions | Any function may be used many times, each with its own parameters. At most 100 functions in all, counting those under `times`; fewer is fine. The result reports the count |
| Out | No file of the function: it stays only in the answer as received (`reply.txt`). The cost is drawn as a picture, one pixel per 0.05 m cell (`cost.png`), and shown on one self-contained page (`vlm_result.html`) with the inputs, the number of functions used, the tally by function and the model's notes. `cost_vlm.npy` holds the same values for the planner |
| Which model | The call goes through the OpenAI API with the key in `.env` (`scripts/run_vlm.py`), to `gpt-5.5-2026-04-23`. The grid trials used Claude Opus agents, so a difference between the two may come from the model as well as from the prompt |

A hand-written sample reply on UCSD 4 went through the whole path: parsed, evaluated, drawn and shown in 3D. With a slope term the flat plateaus stay cheap and only their sides are costly, which is what the prompt asks for. The sample was written to test the code and is not a result. The other six trial maps have inputs in `data/vlm_function/<candidate>/` from before the 100-function line was added; `scripts/run_vlm.py` writes them again when it runs.

**First call, UCSD 4 (11-17).** `gpt-5.5-2026-04-23` at its default (medium) reasoning answered in 43 s with a valid function. A first try as one plain request got no answer within 15 minutes and was abandoned; background mode, which checks on the job every 10 s, fixed it. Result page: `data/vlm_function/UCSD_04/vlm_result.html`.

| | Grid prompt (Claude Opus agent) | Function prompt (gpt-5.5) |
| --- | --- | --- |
| Functions used | none (256 ratings) | 16 in 14 terms: anisotropic RBF 7, logistic 4, Gaussian mixture 2, inverse distance 2, tanh 1 |
| Cost vs each 2 m square's obstacle share (r) | 0.84 | 0.92 |
| Mean cost on obstacle cells | 0.58 | 0.99 |
| Mean cost on free ground | 0.23 | 0.25 |
| Range | 0.05 to 0.85 | 0.04 to 1.00 |
| Free squares costed well above their obstacle share | 9 | 5 |
| Tokens | | 4832 in, 4208 out (3102 of them reasoning) |

**The cost follows steepness, and flat tops stay cheap.** Three slope terms (logistic at 7 and 13 degrees, tanh from 16) carry most of it, so the plateaus are green and the banks red, with a sharp drop at each brow, as the prompt asks. Two clearance terms add a buffer beside black cells. Seven anisotropic RBFs and a Gaussian mixture of seven bumps add 0.06 to 0.14 on banks, rims and rough ground the model named; a small negative term favours broad flat clear areas.

**It follows the obstacle map more closely than the grid did.** The slope and clearance terms trace the black cells, so r rises from 0.84 to 0.92. The model's own judgment is in the placed shapes, a small part of the cost. This is the open part of Q4: with slope and clearance as inputs, the function restates the geometry the planner already charges for. Model and prompt both changed, so the two columns do not separate their effects.

## Problem statement

Given a classified height map with a start and a goal, produce the path a careful driver of the kart would take.

| Item | Definition |
| --- | --- |
| Model inputs | Classified height map (ground height and label), obstacle map, start, goal |
| Output | A smooth path as a fixed number of ordered waypoints |
| Labels | Weighted A* routes on the VLM's cost map, smoothed |
| Cost map | Used to plan the training routes. Never a model input |
| Constraint | No privileged simulator information: no segmentation, no object poses |

## Decision log

| Date | Topic | Decision | Status |
| --- | --- | --- | --- |
| 11-12 | Robot | Four-wheel kart, roughly 40 cm by 70 cm | Stands |
| 11-12 | Stages | Stage 1 in simulation on generated terrain; Stage 2 on the kart with lidar SLAM (Oren) | Stands |
| 11-12 | Gazebo | Out of the data pipeline. Used for evaluation only | Stands |
| 11-12 | Planner | Weighted A* on the cost-weighted grid | Stands |
| 11-12 | Map content | Terrain only. No tree or building models | Stands; the new data is bare earth, so it holds neither (Q10) |
| 11-12 | Cost labels | No hand-labelled costs | Stands |
| 11-12 | Path quality | The model should output smooth paths | Stands |
| 11-13 | Learning scheme | An iterative loop with the VLM inside it | Replaced 11-16 |
| 11-13 | Model inputs | Height map, obstacle map and bird's-eye colour image | Replaced 11-16 |
| 11-13 | Scores to cost | Repeated VLM scores per patch, Bayesian bootstrap, risk-adjusted cost | Not needed if the VLM writes the map directly. Code kept |
| 11-13 | Terrain scale | Start at 1/4 | To revisit: 1/4 does not work at 0.05 m cells (findings above) |
| 11-14 | Step limit | Height change measured per cell length | Replaced 11-16 by the kart's step rule |
| 11-16 | Learning scheme | One pass. The VLM is not in the training loop | New |
| 11-16 | Model inputs | Classified height map and obstacle map. No bird's-eye image | New |
| 11-16 | Obstacle map | The kart's traversability rules from `erl_gpu_maps` | New |
| 11-16 | VLM | Gives one cost map per site, directly, for 10 sites | New |
| 11-16 | Dataset | 10 sites, 100 start and goal pairs each, 1000 samples | New |
| 11-16 | Order | Finish and look at the classified height map before choosing sites | New |
| 11-16 | Site data | Places in the USA from USGS 3DEP 1 m bare-earth elevation, fetched directly. UCSD campus is one site. Replaces the terrain generator as the source | New |
| 11-16 | Finding sites | Generate a few large areas of different terrain, scan them for map-sized windows, look at the best in 3D | New |
| 11-17 | The VLM | Claude is the VLM. Each map goes to a fresh Claude Opus agent with no other context; the prompt is fixed and saved with each result (`terrainpath/vlm.py`, `PROMPT`) | Replaced 11-17 for the function prompt by an OpenAI model through the API (below) |
| 11-17 | What the VLM sees | Only two images: the ground height (coloured, shaded, with a scale in metres) and the obstacle map (black and white), with the same lettered 16 x 16 grid over both. Not the labels, slope or clearance layers | Stands; since revision 12 the grid is labelled in metres, not letters and numbers |
| 11-17 | The VLM's answer | A 16 x 16 grid of danger ratings, one per 2 m square | Replaced 11-17 by a cost function (next row) |
| 11-17 | The VLM's answer | A cost function cost(x, y), clamped to 0 to 1, built from a fixed library of simple functions of the position, slope, height and clearance. Evaluated at any point; on the map's cells for the planner | New (the user) |
| 11-17 | Hills in the prompt | Cost follows steepness, not height: a flat hilltop can be cheap right after a costly climb | New (the user) |
| 11-17 | How many functions | Any function may be reused; at most 100 functions per map, counting those under `times`; fewer is fine | New (the user) |
| 11-17 | What step 6 writes | No JSON file of the function. The cost is a picture (one pixel per 0.05 m cell) in an HTML page, with the number of functions used | New (the user; the resolution was left to us) |
| 11-17 | The VLM, for the function prompt | An OpenAI vision model through the API, with the key in `.env`: `gpt-5.5-2026-04-23`, the newest model the key lists with a dated snapshot | New (the user asked to use the key) |
| 11-17 | Robot size in the prompt | 0.43 m wide and 0.7 m long. The width is the Jackal's, from the lab config; the length is the kart's provisional `kart.length_m` | New (the user asked for the length) |

## Open questions

These need an answer before the step they block.

| # | Question | Blocks | Position |
| --- | --- | --- | --- |
| Q1 | Does "classified" mean the kart's labels (traversable, step, slope), or terrain classes such as grass and gravel? | Model inputs | Built as the kart's labels, since `terrain_cuda.py` defines exactly those. Terrain classes would need a source (Q2) |
| Q2 | Where do semantic classes come from with no bird's-eye image? | Semantic height map; perhaps the VLM's input | Not decided. The 3D page shows a stand-in guessed from the generator's aerial colours, only to look at. Options: classes from the aerial image used offline, a land-cover product, or the kart's own semantic map in Stage 2 |
| Q3 | What is the VLM shown to write a cost map? | Step 6 | Settled 11-17: a height image and an obstacle image with a shared grid (decision log). Semantics would be a third image if Q2 is settled |
| Q4 | In what form does the VLM give the cost map? | Step 6 | Settled 11-17: a cost function built from a library of simple functions (decision log; "The VLM's cost as a function"). The 16 x 16 grid is replaced. Still open: whether the function should see slope and clearance at all. With them, the model can restate the geometry the planner already charges for (`1 + w_g (slope / 20°)²`) and the obstacle margin. Without them, it can only place shapes by eye |
| Q5 | Site size and scale | Step 5 | 0.05 m cells; a map of 32 m (640 cells), like the kart's. With 1 m data the shrink can be far milder than 1/40: 1/10 is used for now (a map is 320 m of real ground). See the scale comparison below |
| Q6 | Which limits: the Jackal's (in the lab config) or the kart's own? | Step 3 on real sites | Jackal's for now: width 0.43 m, step 6 cm, slope 20 degrees |
| Q7 | How is a model tested with 10 sites? | Evaluation | Hold out 2 sites entirely, or hold out queries on every site. 1000 samples over 10 maps is small: use the 8 symmetries (built) and several routes per query |
| Q8 | Is the obstacle map a yes or no mask, or the distance field? | Model inputs | Both are written. Start with the mask |
| Q9 | Should unknown ground be an obstacle for the model? | Model inputs | Yes: the kart's planner does not drive onto it either |
| Q10 | Should buildings be obstacles on campus sites? | UCSD site | The elevation is bare earth: buildings are removed and leave flat pads. Building outlines from OpenStreetMap could be added as `raised` cells. Not done |
| Q11 | Should some of the 10 sites be open maps, almost all traversable, and how cluttered may the others be? | Choosing sites | Raised 11-17. The scan keeps free share at 50 to 85 %, so picks run up to 43 % obstacle and open places such as PalouseHills give none (findings below). Proposed: raise the floor to 70 %, and add an open band (obstacle under 2 %) ranked by relief. Not decided |
| Q12 | On open ground, should a route go along the low ground (valley, ditch) or over the hill? | Step 7 cost; matters most for open maps (Q11) | Raised 11-17. The geometric cost is `1 + w_g (slope / 20°)²` per metre: it does not depend on the direction of travel. Climbing straight up, going down, and driving across a slope all cost the same, and height gained costs nothing in itself. So the planner goes round a hill or along a valley floor when that is shorter in cost, and when it must cross it picks the narrowest gentle part, at any angle. Not decided: whether to charge for climbing and for driving across a slope (tipping), and whether low ground needs the VLM (wet or soft) |

## Choosing the 10 sites

Sites are chosen by looking at each candidate's classified height map, as agreed. The summary each run prints gives numbers to sort candidates by before looking.

| Measure | Why it matters | A usable range, to be tuned |
| --- | --- | --- |
| Share where the kart's centre fits | Too low and there is nowhere to drive; too high and every route is a straight line | 50 to 85 % |
| Share of that in one connected region | Start and goal must be joined | Over 90 % |
| Hazard patches between likely starts and goals | Routes need something to go around | Several, spread over the map |
| Relief and slope spread | Variety between sites | Different across the 10 |

`scan.py` does this: it classifies a whole place, measures every 32 m window at 8 m steps, and builds the best as candidate maps with their 3D pages (`data/kart10/scan/<place>/scan_overview.png`, `data/kart10/candidates/`).

Where the choice stands:

| | |
| --- | --- |
| Places scanned | 22 fetched: 20 with candidate maps, 1 too gentle (PalouseHills), 1 too flat to scan (MammothCaveKarst). The list is in [TERRAIN_DATA.md](TERRAIN_DATA.md), section 3 |
| Candidate maps built | 110, each with a 3D page; all in the gallery `data/kart10/index.html` |
| Still to decide | The scale (Q5); how many of the 10 come from each place; which other kinds of terrain to add; whether the campus gets buildings (Q10) |
| Not yet looked at | Whether two maps from the same place are different enough to count as two sites |

## Roadmap

| Phase | Work | Gate (exit criterion) | State |
| --- | --- | --- | --- |
| 0 · Building blocks | Loading, alignment, planner, smoothing, dataset loader, metrics | Tests pass | Done (11-14) |
| 1 · Classified height map | The kart's rules on a height grid; 3D view | The map and its labels can be seen in 3D and look right | Done on the sample site (11-16) |
| 2 · Ten sites | Fix cell size, map size and scale. Generate candidates, classify, look, pick 10 | Each site passes the measures above and the 10 differ | Started (11-16): data source, scan and first candidates |
| 3 · VLM cost maps | Decide what the VLM sees and returns (Q3, Q4). One cost map per site | Routes on the VLM's map differ from shortest paths in ways that look sensible in the 3D view | Started 11-17: input format and a first trial with a grid answer. The answer is now a cost function; first API call made on UCSD 4, six maps to go |
| 4 · Routes and dataset | Switch the planner and the dataset to the new maps. 100 start and goal pairs per site | 1000 samples; every route clear of obstacles by the kart's margin | |
| 5 · Diffusion model | Train once on the 1000 samples | On held-out queries or sites, model paths are valid and cost close to A* | |
| 6 · Gazebo evaluation | Drive a kart model along model and baseline paths | Rollouts agree in direction with the cost | |
| 7 · Stage 2 on the kart | Maps from the kart's own stack, which already gives ground, labels and field | Defined when Stage 1 results are in | |

Stage 2 gets easier with this design: the kart's stack publishes the same ground, labels and field the model is trained on, so no second map format is needed.

## What happens to the earlier work

| Part | Fate |
| --- | --- |
| `site.py`, `align.py`, config, runner | Kept. The aerial image is still read, for people to look at, but is no model input |
| `geometry.py` (slope and step thresholds, inflation) | Replaced by `terrain.py`. Still used by the planner until Phase 4 switches it over |
| `belief.py` and the belief provider in `semantics.py` | Not on the path any more. Kept: `FileSemantics` can load a VLM cost map as it is, and the bootstrap is there if the VLM is asked for a map several times |
| `fusion.py`, `expert.py`, `metrics.py` | Kept. They need the new obstacle map and field in place of the old masks |
| `dataset.py` | Kept, with a new sample layout: ground height, labels, obstacle map. The colour tile goes |
| Rounds (`round_<n>` folders, `compare_rounds`) | One round only. The code can stay as it is |
| The loop's findings (unscored ground, the yardstick, loop against one-shot) | Closed. They applied to the loop |

## Baselines and metrics

| Baseline | What it shows |
| --- | --- |
| Shortest path on the obstacle map | The floor |
| A* with no VLM cost (distance plus slope) | What the VLM's cost map adds |
| Model without the label channel | What the classification adds over height alone |
| Predicted cost map + A* | Whether a path model beats a cost model |

| Metric | Definition |
| --- | --- |
| Validity | Share of paths that keep the kart's centre where it fits |
| Cost ratio | Cost of the model's path over the A* route's cost, on the VLM's cost map |
| Smoothness | Maximum curvature against the kart's turning radius |
| Held-out performance | The same three on sites or queries never trained on |

## Risks

| Risk | Early sign | Fallback |
| --- | --- | --- |
| 1000 samples over 10 maps is too few; the model memorises the maps | Good on training sites, poor on held-out ones | Symmetries, more queries per site, crops of larger sites |
| Bare-earth terrain lacks the obstacles a kart meets: no buildings, trees, curbs | Campus maps are emptier than the real campus | Add building outlines as `raised` cells (Q10), or use real kart maps for some sites |
| The VLM's cost map is arbitrary without colour | Cost does not follow anything visible in the map | Settle Q2 and Q3 first; compare against the no-VLM baseline |
| Shrunk terrain (1/10) is unlike real ground at kart size | Stage 2 maps look nothing like the training maps | Choose scale by matching hazard size to what the kart's own maps show |
| The Jackal's limits are not the kart's | Kart drives what the map blocks, or the reverse | Change the `terrain` config and rebuild; it takes seconds per site |

## Sources

- `ExistentialRobotics/erl_sdf_navigation` (private), `ros/erl_gpu_maps/erl_gpu_maps/reach.py`, `terrain_cuda.py`, `band_field.py`, `docs/reference.md`, `ros/erl_ground_nav/config/jackal.yaml`, at commit `d91eeee`, read 2026-11-16.
- USGS 3D Elevation Program (3DEP), bare-earth elevation, dynamic image service at `elevation.nationalmap.gov` (`3DEPElevation/ImageServer`), queried 2026-11-16. Public domain.
- [gazebo_terrain_generator](https://github.com/saiaravind19/gazebo_terrain_generator), README and source, read 12 and 13 Nov 2026. Its files are described in [implementation.md](implementation.md), section 5. No longer the source of sites.
- [Bootstrapped LLM Semantics for Context-Aware Path Planning](https://arxiv.org/abs/2511.11967), arXiv 2511.11967 v1, read 12 Nov 2026. The method behind `belief.py`.
- Prior work to read, named from memory and not checked here: Diffuser (Janner et al., 2022), Diffusion Policy (Chi et al., 2023), Motion Planning Diffusion (Carvalho et al., 2023).
