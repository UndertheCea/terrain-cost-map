"""Step 12 part 2: did round 1 routes move away from the expensive block?"""
import json, hashlib
from pathlib import Path
import numpy as np
from terrainpath.config import load_config
from terrainpath.expert import resample_route

cfg = load_config("configs/default.yaml", "configs/dev_joshimath.yaml")
folder = Path(cfg.paths.data_dir) / "Joshimath"
blk = json.load(open(folder / "dry_run_block.json"))
x0, y0, x1, y1 = blk["box_xy_m"]

def load(n):
    return [json.loads(l) for l in open(folder / f"round_{n}" / "routes.jsonl")]

def inside_len(poly):
    p = resample_route(np.array(poly), 2000)
    seg = np.hypot(*np.diff(p, axis=0).T)
    mid = (p[1:] + p[:-1]) / 2
    m = (mid[:, 0] >= x0) & (mid[:, 0] < x1) & (mid[:, 1] >= y0) & (mid[:, 1] < y1)
    return float(seg[m].sum())

r0, r1 = load(0), load(1)
def by_preset(routes, base):
    d = {}
    for r in routes:
        if r["is_shortest"] != base:
            continue
        for p in r["presets"]:
            d[(r["query_id"], p)] = r
    return d
a, b = by_preset(r0, False), by_preset(r1, False)
crossing = [k for k in a if inside_len(a[k]["polyline_xy"]) > 0]
la = [inside_len(a[k]["polyline_xy"]) for k in crossing if k in b]
lb = [inside_len(b[k]["polyline_xy"]) for k in crossing if k in b]
print(f"(query, preset) pairs whose round-0 route crosses the block: {len(la)}")
print(f"  metres inside the block, round 0: total {sum(la):.1f}, mean {np.mean(la):.2f}")
print(f"  metres inside the block, round 1: total {sum(lb):.1f}, mean {np.mean(lb):.2f}")
print(f"  pairs that left the block entirely in round 1: {sum(1 for v in lb if v == 0)} of {len(lb)}")
print(f"  pairs with less length inside: {sum(1 for x, y in zip(la, lb) if y < x - 1e-6)}, more: {sum(1 for x, y in zip(la, lb) if y > x + 1e-6)}")
for preset in [p for p in json.load(open(folder / 'round_1' / 'expert.meta.json'))['config']['fusion']['presets']]:
    pa = [inside_len(a[k]['polyline_xy']) for k in crossing if k[1] == preset and k in b]
    pb = [inside_len(b[k]['polyline_xy']) for k in crossing if k[1] == preset and k in b]
    if pa:
        print(f"  {preset:9s}: {len(pa)} pairs, inside {sum(pa):.1f} m -> {sum(pb):.1f} m")
sa, sb = by_preset(r0, True), by_preset(r1, True)
same = sum(1 for k in sa if k in sb and sa[k]["polyline_xy"] == sb[k]["polyline_xy"])
print(f"shortest baselines identical across rounds: {same} of {len(sa)}")
total = [inside_len(r["polyline_xy"]) for r in r0 if not r["is_shortest"]], [inside_len(r["polyline_xy"]) for r in r1 if not r["is_shortest"]]
print(f"all training routes, metres inside block: round 0 {sum(total[0]):.1f}, round 1 {sum(total[1]):.1f}")
q0 = hashlib.sha256(open(folder / 'queries.jsonl', 'rb').read()).hexdigest()[:16]
print("queries.jsonl sha", q0)
