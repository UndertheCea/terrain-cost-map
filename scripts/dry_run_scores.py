"""Step 12 part 1: append made-up scores that make one block of patches expensive."""
import json, sys
from pathlib import Path
import numpy as np
from terrainpath.config import load_config
from terrainpath.belief import patches_on_paths, append_scores, patch_grid_shape

cfg = load_config("configs/default.yaml", "configs/dev_joshimath.yaml")
folder = Path(cfg.paths.data_dir) / "Joshimath"
routes = [json.loads(l) for l in open(folder / "round_0" / "routes.jsonl")]
train = [r for r in routes if not r["is_shortest"]]
shape = tuple(np.load(folder / "height.npy", mmap_mode="r").shape)
counts = patches_on_paths([np.array(r["polyline_xy"]) for r in train], shape, cfg)
prows, pcols = patch_grid_shape(shape, cfg.belief.patch_cells)
grid = np.zeros((prows, pcols))
for (pr, pc), n in counts.items():
    grid[pr, pc] = n
B = int(sys.argv[1]) if len(sys.argv) > 1 else 8
# block of BxB patches with the most route crossings, kept away from the site edge
best, arg = -1, None
for r0 in range(2, prows - B - 2):
    for c0 in range(2, pcols - B - 2):
        s = grid[r0:r0 + B, c0:c0 + B].sum()
        if s > best:
            best, arg = s, (r0, c0)
r0, c0 = arg
block = [(pr, pc) for pr in range(r0, r0 + B) for pc in range(c0, c0 + B)]
recs = [{"patch": [pr, pc], "score": 1.0, "round": 1,
         "provenance": {"source": "dry_run_made_up", "note": "step 12: make one block expensive"}}
        for (pr, pc) in block for _ in range(10)]
append_scores(folder / "belief.jsonl", recs, shape, cfg.belief.patch_cells)
cell, P = cfg.grid.cell_size_m, cfg.belief.patch_cells
box = [c0 * P * cell, r0 * P * cell, (c0 + B) * P * cell, (r0 + B) * P * cell]
json.dump({"patch_block": [r0, c0, B], "box_xy_m": box, "crossings_in_block": best,
           "n_scores": len(recs)}, open(folder / "dry_run_block.json", "w"), indent=2, sort_keys=True)
print("block patches rows", r0, "-", r0 + B - 1, "cols", c0, "-", c0 + B - 1, "box m", box,
      "crossings", best, "scores", len(recs))
