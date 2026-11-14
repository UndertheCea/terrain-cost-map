# Terrain Traversal Path Diffusion: Roadmap and Design Decisions

Revision 5 · 2026-11-14 · findings from the build so far added; the design is unchanged from revision 4

Implementation instructions for the building blocks are in [implementation.md](implementation.md).

## Summary

The plan is a loop in which a diffusion path planner and a VLM-built cost map improve each other over several rounds. The diffusion model proposes paths; the VLM scores the ground those paths cross; the scores sharpen a cost map; weighted A* on that map gives better routes; the model is retrained on them. No hand-labelled or "true" cost is used anywhere in training.

The model sees a height map, an obstacle map and a bird's-eye colour image, and outputs a smooth path for a small four-wheel kart.

The work has two stages:

- **Stage 1 (this plan):** terrains from the public `gazebo_terrain_generator`, scaled to 1/4, simulation only.
- **Stage 2 (later):** the real kart, with the lidar SLAM system from the lab's earlier Oren project supplying the maps.

Two things the loop needs that the notes do not yet cover (hard questions 1 and 2):

- **A reason to exist.** The loop must beat scoring every patch of ground once with the same number of VLM calls.
- **An outside yardstick.** Training needs no true cost, but showing that round 3 is better than round 1 needs a fixed measure the loop cannot influence.

## How the loop works

A round has five steps, and the cost map carries what was learned from one round to the next.

```mermaid
flowchart TD
    G["1. Terrain generator<br/>Real-world site, buildings off"] --> A["2. Scaling and alignment<br/>Height map and bird's-eye colour image on one grid, at 1/4 scale"]
    A --> R0["Round 0 start<br/>VLM gives each tile a coarse, vague cost map"]
    R0 --> U
    subgraph Loop["One round of the loop"]
        P["3. Propose<br/>Diffusion model samples several paths per query"]
        L["4. Look<br/>VLM scores the ground along those paths, several times per spot"]
        U["5. Update<br/>Scores join the cost belief; bootstrap and a risk measure turn it into a cost map"]
        S["6. Improve<br/>Weighted A* on the new cost map; routes smoothed"]
        T["7. Distil<br/>Retrain the diffusion model on the improved routes"]
        P --> L --> U --> S --> T --> P
    end
    T --> E["8. Measure<br/>Fixed held-out queries, scored the same way every round"]
```

| Step | What happens | Who does it |
| --- | --- | --- |
| Round 0 | The VLM looks at each tile once at coarse resolution and scores a few large patches. This is the vague first cost map. There is no model yet, so the round skips to step 5 | VLM |
| 3. Propose | For each query the model samples several paths. Early on they are poor, which is expected | Diffusion model |
| 4. Look | The paths are drawn on the bird's-eye image. The VLM scores the patches the paths cross, each several times. Patches where paths disagree, or that have few scores, get priority | VLM |
| 5. Update | New scores are added to each patch's history. A Bayesian bootstrap over the history gives a spread of plausible danger values; a risk measure (CVaR) turns the spread into one cost. This is the method of the bootstrapped-LLM paper, applied to patches of ground | Maths, no model |
| 6. Improve | Weighted A* plans on geometry cost plus the updated semantic cost. Routes are smoothed | Search |
| 7. Distil | The model is retrained or fine-tuned on the improved routes | Training |
| 8. Measure | The model's paths on fixed held-out queries are scored with the yardstick | See hard question 2 |

**What each part contributes.** New information enters only through VLM calls and the height map. The diffusion model does not make the cost more accurate by itself. Its jobs are to decide where the VLM should look, so calls are spent on ground that routes actually use, and to make planning fast and smooth once the loop has settled.

**What to call it.** The closest established name is expert iteration: a fast learner proposes, a slow improver (here the VLM plus search) corrects, and the learner is trained on the corrections. It is not reinforcement learning in the strict sense, since no reward comes from driving, and not self-supervised in the strict sense, since the VLM supplies the judgments. "Iterative VLM-in-the-loop refinement" is an accurate plain description.

## Decision log

| Date | Topic | Decision |
| --- | --- | --- |
| 11-12 | Robot | Four-wheel kart, roughly 40 cm by 70 cm |
| 11-12 | Stages | Stage 1 in simulation on generated terrain; Stage 2 on the kart with lidar SLAM (Oren) |
| 11-12 | Gazebo | Out of the data loop. Used for evaluation only |
| 11-12 | Planner | Weighted A*: A* on the cost-weighted grid |
| 11-12 | Map content | Terrain only. No tree or building models |
| 11-12 | Cost labels | No hand-labelled costs |
| 11-12 | Obstacle map | Derived from the terrain; kept so later indoor maps can mark forbidden areas |
| 11-12 | Path quality | The model should output smooth paths |
| 11-13 | Learning scheme | An iterative loop: model proposes, VLM judges, cost map updates, model retrains. Replaces the one-way teacher and student design |
| 11-13 | Model inputs | Height map, obstacle map and bird's-eye colour image. Replaces the 11-12 decision to leave colour out |
| 11-13 | Cost-map method | Option B: the VLM scores the terrain directly from the height map and the bird's-eye image. No class chart |
| 11-13 | Scores to cost | The bootstrapped-LLM paper's method: repeated VLM scores, Bayesian bootstrap, risk-adjusted cost |
| 11-13 | True cost | Not needed for training |
| 11-13 | Terrain scale | Start at 1/4 and look at the result |
| 11-14 | Step limit | Height change is measured per cell length, so the step limit no longer acts as a second, stricter slope limit |

## Findings from the build so far (11-14)

The building blocks in [implementation.md](implementation.md) are being built by a separate agent. Site loading, alignment, geometry, the cost belief, cost fusion, the planners, route smoothing, query sampling and the metrics are done and tested. Per-round route planning, the dataset writer and the pipeline runner are still to come. Nothing can be trained yet: no routes have been written, and the model itself is outside this build.

Two things turned up that need a decision.

**The sample site is too steep for the kart.** Shrinking the terrain by the same factor in every direction leaves every slope as it was, so 1/4 scale does not make a mountain gentler. Joshimath has a median slope of 34.6 degrees, and only 13 % of it is under the provisional 20 degree limit. Development now uses the gentlest 1280 m window of the site, where 62 % is under 15.8 degrees. The options are gentler sites, a smaller scale for height than for distance (which does flatten the ground, and is already a separate setting), or a higher slope limit once the kart's real one is known.

**The neutral prior for unscored ground stops the loop early.** A small simulation stands in for the loop: a hidden danger value per patch, a noisy scorer in place of the VLM, the planner in place of the model. The best route needs a safe crossing two patches to the side of the straight line.

| Assumed danger of unscored ground | Result over 10 rounds | Patches scored, of 64 |
| --- | --- | --- |
| 0.5 (the current default; ordinary ground is 0.3) | Tries the two neighbouring crossings, finds them bad, returns to its first route and stays. Never finds the safe crossing | 13 |
| 0.3 (same as ordinary ground) | Finds the safe crossing by round 5 at the latest and stays on it, in all 6 seeds tried | 23 to 33 |

This is hard question 3 with numbers on it. The simulation has one proposed path per round; the real model samples several, which is a second source of exploration this test does not have. The test is `tests/test_loop_properties.py`.

## Problem statement

Given a terrain and a start and goal, produce the path a careful driver of the kart would take. Plain A* returns the shortest path, but in the field slope and surface matter too.

| Item | Stage 1 definition |
| --- | --- |
| Model inputs | Height map, obstacle map, bird's-eye colour image, start, goal |
| Output | A smooth path as a fixed number of ordered waypoints |
| What the VLM sees | The bird's-eye image and a shaded view of the height map, with paths and patch marks drawn on |
| Labels | Weighted A* routes on the current cost map, smoothed, renewed every round |
| Semantics | Never given to the model as a label or cost channel; it absorbs them from the routes and the colour image |
| Constraint | No privileged simulator information: no segmentation, no object poses |

## What the terrain generator gives us

The generator turns a polygon drawn on a real-world map into a Gazebo world, and two of its output files are the raw inputs for Stage 1. Facts below are from the [gazebo_terrain_generator](https://github.com/saiaravind19/gazebo_terrain_generator) README and source, read on 12 and 13 Nov 2026.

| Output file | What it is | Use here |
| --- | --- | --- |
| `mesh/height_map.png` | 16-bit grayscale height map, always square, side 257 to 4097 pixels | Model input; slope cost; shown to the VLM as shaded relief |
| `mesh/aerial.png` | Stitched satellite texture | Model input; shown to the VLM |
| `{world_name}.world` | Gazebo world, holding the terrain's size in metres | Extents for the loader; closed-loop evaluation |

On the question of the generator's cell size:

- **Height pixels.** The height map is stretched over the site, so one pixel covers the site's width divided by the image side. The Joshimath sample is 15.4 km over 2049 pixels, about 7.5 m per pixel.
- **Real height detail.** The underlying elevation data is about 30 m per sample, then blurred, whatever the pixel size. A 1 km site has about 33 real samples across.
- **At 1/4 scale** that detail becomes 7.5 m, still a smooth ramp next to a 0.4 m kart. Slope is the only geometry the height map carries at this scale.
- **Colour pixels.** About 1 m at the default zoom 17, about 2 m in the Joshimath sample. At 1/4 scale, 0.25 to 0.5 m.

Other settings and gaps:

- **Turn "Include Buildings" off.** It defaults to on.
- **Trees, bushes and trails are paint.** They are in the colour image and not in the height map.
- **A non-square site has non-square height pixels and gray filler in the image.** The loader handles both ([implementation.md](implementation.md), section 5).
- **No batch mode is documented.** Ten sites by hand is fine.
- **It needs a Mapbox token, and the default imagery is Google satellite tiles.** Check the terms before publishing a dataset.

## Decisions

Most earlier decisions are now settled; the open ones are about how the loop runs.

| # | Decision | Status | Position |
| --- | --- | --- | --- |
| D1 | Model inputs | Settled | Height + obstacle + bird's-eye colour. A height-and-obstacle-only model is trained as the comparison, since it is the one a lidar-only kart could run |
| D2 | Privileged information | Settled | No simulator segmentation or poses anywhere |
| D5 | Colour source | Settled | The generator's aerial texture |
| D7 | Hand-labelled costs | Settled | None |
| D10 | Planner | Settled | Weighted A* on the cost map |
| D13 | Robot | Partly settled | Four-wheel kart, about 0.4 m by 0.7 m. Still needed: maximum slope, side slope, step height |
| D14 | Terrain scale | Settled to start | 1/4, same factor for height. Revisit after the first site |
| D15 | Cost-map method | Settled | VLM scores the terrain directly; scores become cost by bootstrap and a risk measure |
| D17 | Obstacle map | Settled | From the terrain. Recommended: random forbidden zones in training so the model learns to obey it |
| D18 | Unit the VLM scores | Open | A grid of patches is the simple start. Patch size is a config value |
| D19 | What the VLM is shown and asked | Open | Bird's-eye image plus shaded relief, with numbered patch marks and the proposed paths drawn on. A danger score from 0 to 1 per marked patch |
| D20 | Which patches get looked at each round | Open | Patches on proposed paths, ranked by how much the paths disagree there and how few scores the patch has |
| D21 | Cost of a patch nobody has scored | Open | A neutral prior. Whether unscored ground should look cheap (inviting exploration) or expensive (caution) is hard question 3 |
| D22 | Stopping rule | Open | Stop when the cost map and the yardstick stop moving between rounds |
| D23 | Retrain or fine-tune each round | Open | Fine-tune, with a full retrain at the end as a check |
| D24 | Yardstick | Open | Hard question 2 |
| D3 | Grid resolution | Open | Cell size about 0.2 m after scaling |
| D8 | Geometric cost form | Open | Slope magnitude with a hard cutoff |
| D9 | Fusion rule | Open | cost = 1 + w_g x geometry + w_s x semantics; cells over the kart's limits blocked |
| D16 | Route smoothing | Open | Smooth A* routes before training; re-check cost |
| D11 | Path representation | Open | 64 waypoints, evenly spaced, in tile coordinates |
| D12 | Denoiser and conditioning | Open | CNN map encoder, transformer denoiser, endpoints clamped |

## Hard questions

Six questions need a position; the first two decide whether the loop is a result or just a procedure.

### 1. What does the loop add over scoring everything once?

The label in every round is a weighted A* route on the cost map. So the simplest rival has no loop: have the VLM score every patch of every site several times, build one cost map, plan, and train once. If that is affordable and just as good, the loop is unnecessary.

The loop's case rests on three things, and each should be tested:

- **Fewer VLM calls.** The model points the VLM at ground that routes actually use, instead of every patch.
- **Better judgments.** A patch scored with a path drawn through it and its surroundings in view may be judged better than a patch scored alone.
- **Path-level feedback.** The VLM can object to a whole route, which patch scores cannot express.

**Position:** make "score everything once with the same number of VLM calls" the main baseline. The headline result is the yardstick against VLM calls spent, loop against one-shot.

### 2. A closed loop needs an outside yardstick

Agreed that training needs no true cost. But the loop grades itself: the VLM that shapes the cost map also shaped the routes, so cost on the loop's own map will always improve. Without something outside, it cannot be shown that later rounds are better, or noticed if the loop drifts toward a VLM habit such as always preferring pale ground.

**Position:** fix one yardstick before round 1 and never train on it. Candidates, cheapest first:

- A separate VLM judge with a different prompt, or a different model, comparing pairs of routes on held-out queries.
- A blind human comparison on a few dozen held-out queries per round.
- Gazebo rollouts of the kart model: success, tilt, energy.
- Stability: the same loop run twice from different seeds should reach similar cost maps.

### 3. Ground the VLM has not scored

Unscored patches need a cost, and the choice steers the loop. If unscored ground looks expensive, routes stay in already-scored corridors and the loop never finds better ones. If it looks cheap, routes wander into unknown ground and the labels are unreliable until it is scored.

**Position (revised 11-14):** unscored ground should start no more expensive than ordinary scored ground, and every round should spend a fixed share of its VLM calls on unscored patches near proposed paths. The first half is new: in simulation a prior of 0.5 against ordinary ground at 0.3 was enough to stop the loop after three rounds (see the findings above). The risk measure handles the other side: a patch with few or conflicting scores gets a cautious cost. The two pull against each other, since the risk measure makes thinly scored ground dearer, so the prior and the risk level have to be tuned together.

### 4. Applying the paper to terrain

The paper [Bootstrapped LLM Semantics for Context-Aware Path Planning](https://arxiv.org/abs/2511.11967) (Amani, Beheshti, Akhavian, 2025) and its code at [DiceLabs/bayesian-pathfinding](https://github.com/DiceLabs/bayesian-pathfinding) work on building models: named objects, a text-only LLM scoring each object's danger, and a repulsive field pushing paths away from objects. Three things change here:

- **Unit.** Patches of ground instead of named objects. The cost belongs to the patch itself.
- **Input.** A VLM looking at images instead of an LLM reading labels.
- **Accumulation.** The paper scores once. Here scores pile up over rounds, and the bootstrap runs over a patch's whole history.

The paper's spreading of danger around an object carries over as an optional soft edge around expensive patches. Its planner is Multi-Heuristic A*; this project uses weighted A* as decided.

The repository shows no licence, so its code cannot be copied. The method is re-implemented from the paper; ask the authors if reuse is wanted.

### 5. Can a VLM score ground from above?

VLMs are weak at saying exactly where something is in an aerial image, and absolute scores drift between calls. **Position:** draw numbered marks on the image so answers refer to patch numbers; show the shaded height map beside the colour image; ask for scores several times, which the bootstrap needs anyway; and test early whether asking "which of these two patches is easier" gives steadier answers than asking for a number.

### 6. Colour input and the real kart

Keeping the bird's-eye image is right for the loop: the model has to see what the VLM judges by, or it cannot learn what the routes are reacting to. It leaves a question for Stage 2, where the kart has lidar. Either the kart gets a bird's-eye colour source (a camera projected to top-down, or a prior satellite image), or Stage 2 uses the height-only comparison model. The comparison in D1 measures what that would cost.

## Roadmap

Eight phases, each ending in a gate; the loop itself is Phase 4, and Phases 1 to 3 build what it stands on.

| Phase | Work | Gate (exit criterion) |
| --- | --- | --- |
| 0 · First site | Generate one site with buildings off; apply 1/4 scale; look at slope and colour at kart size | The two maps line up by eye; resolution of each is written down; 1/4 is kept or changed |
| 1 · Building blocks | The pipeline in implementation.md: alignment, geometry cost, cost belief, fusion, weighted A*, smoothing, dataset | Tests pass; geometry-only routes on the site look sensible |
| 2 · Vague cost map (round 0) | VLM coarse pass on one site; bootstrap to cost; weighted A* routes. Fix the yardstick | Routes on the vague map are preferred to shortest paths on the yardstick |
| 3 · Diffusion model v0 | Train on round-0 routes with height, obstacle and colour inputs | On held-out tiles, model paths cost close to A* routes on the same map |
| 4 · The loop | Propose, look, update, improve, distil; three to five rounds on two or three sites | **The yardstick improves across rounds, and beats one-shot scoring at the same number of VLM calls** |
| 5 · Scale and compare | 10 sites; baselines and ablations from the experiment spec | Each baseline has a number |
| 6 · Gazebo evaluation | Drive a kart model along generated and baseline paths | Rollout results agree in direction with the yardstick |
| 7 · Stage 2 on the kart | Maps from the Oren lidar SLAM system; field runs | Defined when Stage 1 results are in |

Phase 1 needs no VLM and no GPU. If the Phase 4 gate fails because one-shot scoring is as good, the project still has a working planner; the claim changes from "the loop helps" to "a VLM cost map can train a path model".

## Initial experiment spec

The first experiment uses 10 real-world sites at 1/4 scale, 8 for the loop and 2 held out, and every number below is a proposed starting value.

**Sites.** Sites with visible trails and real relief, spread across terrain types. Buildings off. The 2 held-out sites are never scored by the loop's VLM calls.

**Queries.** A fixed set of start and goal pairs per tile, kept the same in every round so rounds can be compared. A separate fixed set on held-out tiles and sites is for the yardstick only.

**Per round, record:** VLM calls spent; how many patches have scores; how much the cost map changed; the model's cost ratio against A* on the current map; the yardstick.

| Baseline | What it shows |
| --- | --- |
| Shortest path on the obstacle map | The floor |
| A* on the geometry-only cost | What the VLM adds at all |
| Round-0 model, no loop | What the rounds add |
| One-shot scoring of every patch, same VLM calls | Whether the loop is needed (hard question 1) |
| Loop with one VLM score per patch, no bootstrap | What repeated scores and the risk measure add |
| Height-and-obstacle-only model | What colour adds; the lidar-only kart case |
| Predicted cost map + A* | Whether a path model beats a cost model |

| Metric | Definition |
| --- | --- |
| Yardstick | The fixed outside measure from hard question 2, per round |
| Call efficiency | Yardstick against total VLM calls |
| Cost ratio | Cost of the model's path over the A* route's cost, on the current map |
| Validity | Share of paths that cross no blocked cell |
| Smoothness | Maximum curvature against the kart's turning radius |
| Map stability | Change in the cost map between rounds, and between two runs with different seeds |

## Risks and open questions

The largest risk is that the loop only confirms the VLM's first impressions; the outside yardstick and the one-shot baseline exist to catch that.

| Risk | Early sign | Fallback |
| --- | --- | --- |
| Loop adds nothing over one-shot scoring | Equal yardstick at equal VLM calls | Report one-shot as the method; keep the model as a fast planner |
| Loop drifts toward a VLM habit | Own-map cost improves while the yardstick does not | Change what the VLM is shown; add the path-level judgment |
| VLM cannot place scores on the image | Scores do not change when the marks move | Larger patches; pairwise questions |
| Routes never leave scored corridors | Share of scored patches stops growing early | Raise the share of calls spent on unscored ground |
| VLM cost grows too large | Calls per round exceed the budget | Fewer scores per patch; coarser patches; fewer sites in the loop |
| Geometry too smooth at 1/4 | Slope map nearly uniform | Stronger shrinking on larger sites |
| Site too steep for the kart (seen on Joshimath) | Most of the site blocked; few tiles with room for a route | Gentler sites; a smaller scale for height than for distance |

Still open:

- [ ] What is the yardstick? (hard question 2)
- [ ] Which VLM, and what is the budget for calls per round?
- [ ] What are the kart's maximum slope, side slope and step height?
- [ ] Steep sites: pick gentler sites, flatten with a smaller height scale, or both? (findings, 11-14)
- [ ] What should unscored ground cost at the start? Recommended: the same as ordinary ground, not 0.5 (findings, 11-14)
- [ ] Does the kart carry a camera, or will Stage 2 have another bird's-eye colour source?
- [ ] What does the Oren system output, and at what resolution?
- [ ] Will the dataset be published?

## Sources

- [gazebo_terrain_generator](https://github.com/saiaravind19/gazebo_terrain_generator), README and source, read 12 and 13 Nov 2026.
- [Bootstrapped LLM Semantics for Context-Aware Path Planning](https://arxiv.org/abs/2511.11967), arXiv 2511.11967 v1, read 12 Nov 2026.
- [DiceLabs/bayesian-pathfinding](https://github.com/DiceLabs/bayesian-pathfinding), README read 13 Nov 2026. No licence shown.
- Prior work to read, named from memory and not checked here: expert iteration (Anthony et al., 2017), Diffuser (Janner et al., 2022), Diffusion Policy (Chi et al., 2023), Motion Planning Diffusion (Carvalho et al., 2023).
