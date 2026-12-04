# Terrain Path Diffusion

**Teaching a diffusion model to drive a small kart across real terrain: sand dunes, badlands, lava fields, open-pit mines and a university campus.**

Given only a height map, an obstacle map, a start and a goal, the model draws the path a careful driver would take. It never sees a cost function. It learns the routes from examples.

![Real terrain: 2 km squares of 1 m USGS elevation](docs/readme/real_terrain.png)

*Eight of the 67 real places in the dataset, all from USGS 3DEP 1 m bare-earth elevation.*

---

## Result

![A* (white) vs diffusion (magenta) on 11 places the model never saw](docs/readme/diffusion_vs_astar_test.png)

*White: the A\* expert route. Magenta: the diffusion model. Every map comes from a place held out of training (dunes, alluvial fans, moraines, terraced farms, lava, fault country).*

The best model (`diff-w17y-base`, 27 M parameters, 160 000 steps) on **11 unseen test places**:

| Metric | Diffusion, 1 sample | Diffusion, best of 8 | Straight line |
| --- | --- | --- | --- |
| Valid path (no collision) | **65 %** | **82 %** | 40 % |
| Valid where the straight line fails | **45 %** | | 0 % |
| Cost of valid paths vs. A\* (median) | **1.08×** | | |

It does as well on unseen places as on the ones it trained on (66 % on training routes, 65 % on test), so it isn't memorising. Wider and deeper models (40 M to 110 M) didn't help.

---

## How it works

```mermaid
flowchart LR
    A["USGS 3DEP<br/>1 m elevation<br/>2 km square"] --> B["Shrink to 1/10<br/>5 cm cells"]
    B --> C["Kart's rules<br/>step / slope / clear"]
    C --> D["Scan<br/>best 32 m windows"]
    D --> E["VLM writes a<br/>cost function"]
    E --> F["Weighted A*<br/>expert routes"]
    F --> G["Diffusion planner<br/>map + start + goal → path"]
```

### 1. Real places, shrunk to kart scale

Each place is a 2 km square of real bare-earth elevation, shrunk to 1/10 in **both height and distance**, so every slope keeps its real angle. On the miniature, the 0.5 m kart behaves like a 4.3 m vehicle on the real ground. A 32 m window then holds a whole landform with several ways around it.

![Same 32 m map at three scales](docs/terrain_data/scale_footprint.png)

### 2. The kart's own traversability rules

Every 5 cm cell is labelled with the lab navigation stack's rules: a **step** is a height change of more than 6 cm within 10 cm, and a **slope** is a fitted plane steeper than 20°. A distance field then shows where the kart's centre fits.

![UCSD window: height, traversability and clearance in 3D](docs/readme/classified_3d_ucsd04.png)

### 3. A vision-language model writes the cost

A VLM looks at each map once (height and obstacles) and writes a cost function for it: what a careful driver would avoid beyond the hard obstacles, such as ditches, narrow gaps and steep banks. Weighted A\* on `1 + 17·VLM`, with a 0.25 m keep-out margin, produces the expert routes.

![Input height, input obstacles and the VLM's cost map](docs/readme/vlm_cost_ucsd04.png)

### 4. The dataset

- **67 places** across dozens of kinds of ground: dunes, badlands, hoodoos, cinder cones, lava tubes, eskers, drumlins, landslides, fault scarps, mine benches, off-road parks and the UCSD campus
- **495 windows, 39 600 routes**, 80 start/goal pairs per window with varied detours
- **Split by whole places** across 12 terrain families: 48 places to train, 8 to validate, 11 to test

### 5. The diffusion planner

A diffusion model that takes the height and obstacle maps plus start and goal, and denoises a 128-point path. It predicts x₀, uses an SDF-based obstacle loss, and was trained on the NRP Nautilus GPU cluster. It's judged on **one sample, used as it comes out**, with no guidance and no repair.

---

## Repository layout

| Path | What's there |
| --- | --- |
| `terrainpath/` | The pipeline: site loading, kart rules (`terrain.py`), window scan, VLM cost, A\*, 3D views, galleries |
| `scripts/` | Fetching places, building places, running the VLM, A\* tests, figures, 3D route explorer |
| `configs/` | YAML settings (`kart_tenth.yaml` is the 1/10-scale kart) |
| `tests/` | `pytest` suite |
| [`progress.md`](progress.md) | Full status, findings, experiments, decisions and every number |
| [`implementation.md`](implementation.md) | What each module does and its config keys |
| [`ASSUMPTIONS.md`](ASSUMPTIONS.md) | Every choice made where the spec was silent |

`sites/` (downloaded elevation) and `data/` (generated maps, datasets, runs) are not in git. They can be rebuilt with the scripts.

## Quick start

```bash
uv sync

# Fetch a 2 km square of USGS elevation, aimed at mixed ground near a point
uv run python scripts/fetch_3dep.py MyPlace 32.88 -117.23 --aim

# Classify it with the kart's rules and pick candidate 32 m windows
uv run python -m terrainpath.scan MyPlace --override configs/kart_tenth.yaml

# Let a VLM write a cost function for one window (needs OPENAI_API_KEY in .env)
uv run python scripts/run_vlm.py data/kart10/candidates/MyPlace_01/MyPlace data/vlm_function/MyPlace_01

# Tests
uv run pytest
```

## Data source

Elevation: [USGS 3D Elevation Program (3DEP)](https://www.usgs.gov/3d-elevation-program), 1 m bare-earth DEM, public domain.

---

*Research project at UC San Diego, Existential Robotics Lab.*
