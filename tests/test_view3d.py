import base64
import json
import math
import re

import numpy as np
from PIL import Image

from terrainpath import terrain as T
from terrainpath import view3d as V
from terrainpath.config import TerrainCfg, config_from_dict

CELL = 0.05
CFG = TerrainCfg()


def _map(rows=64, cols=80):
    r, c = np.mgrid[0:rows, 0:cols]
    h = (math.tan(math.radians(8)) * c * CELL).astype(np.float32)
    h[:, cols // 2:] += 0.2                       # a curb down the middle
    valid = np.ones((rows, cols), bool)
    valid[:4, :6] = False
    return T.classify(h, valid, CELL, CFG)


def _page_data(path):
    text = path.read_text(encoding="utf-8")
    return json.loads(re.search(r"const D = (\{.*?\});\n", text, re.S).group(1))


def test_layers_cover_the_grid_and_shares_add_up():
    tm = _map()
    rgb = np.zeros(tm.label.shape + (3,), np.uint8)
    rgb[..., 1] = 200                             # all green: vegetation
    layers = {l["key"]: l for l in V.build_layers(tm, CELL, CFG, rgb)}
    assert list(layers) == ["height", "label", "clearance", "slope", "semantic"]
    for l in layers.values():
        assert l["rgb"].shape == tm.label.shape + (3,) and l["rgb"].dtype == np.uint8
    for key in ("label", "clearance", "semantic"):
        assert abs(sum(i["share"] for i in layers[key]["legend"]["items"]) - 1.0) < 1e-6
    # label colours are exactly the label map
    assert np.all(layers["label"]["rgb"][tm.label == T.STEP] == V.LABEL_RGB[T.STEP])
    assert np.all(layers["label"]["rgb"][tm.label == T.UNKNOWN] == V.LABEL_RGB[T.UNKNOWN])
    assert [i["label"] for i in layers["semantic"]["legend"]["items"]] == ["vegetation"]
    assert "semantic" not in [l["key"] for l in V.build_layers(tm, CELL, CFG, None)]


def test_provisional_classes_by_colour():
    rgb = np.zeros((4, 5, 3), np.uint8)
    rgb[0] = (60, 160, 60)      # vegetation
    rgb[1] = (180, 140, 90)     # bare soil
    rgb[2] = (140, 140, 145)    # rock or built
    rgb[3] = (250, 250, 250)    # snow or bright
    cls = V.provisional_semantic_classes(rgb, smooth_cells=1)
    assert [int(cls[i, 0]) for i in range(4)] == [0, 1, 2, 3]
    assert int(V.provisional_semantic_classes(np.full((2, 2, 3), 20, np.uint8), 1)[0, 0]) == 4


def test_page_is_self_contained_and_holds_the_mesh(tmp_path):
    tm = _map()
    out = V.write_view3d(tm, CELL, CFG, tmp_path / "v.html", "Test site", ["fact one"], None)
    text = out.read_text(encoding="utf-8")
    assert "<script src" not in text and "http://" not in text and "https://" not in text
    d = _page_data(out)
    assert d["title"] == "Test site" and d["facts"] == ["fact one"]
    assert (d["rows"], d["cols"]) == tm.label.shape and d["dx"] == CELL
    z = np.frombuffer(base64.b64decode(d["z"]), "<f4").reshape(d["rows"], d["cols"])
    known = np.isfinite(tm.ground)
    assert np.array_equal(z[known], tm.ground[known])
    assert np.all(z[~known] == np.nanmin(tm.ground))          # unknown cells sit at the floor
    assert [l["key"] for l in d["layers"]] == ["height", "label", "clearance", "slope"]
    for l in d["layers"]:
        assert l["img"].startswith("data:image/png;base64,")


def test_large_grids_get_a_coarser_mesh():
    z, stride = V.mesh_heights(np.zeros((1600, 1200), np.float32))
    assert stride == 5 and max(z.shape) <= V.MESH_MAX_SIDE


def test_stage_writes_page_and_png(tmp_path):
    tm = _map()
    for name, arr in (("ground", tm.ground), ("label", tm.label), ("field", tm.field),
                      ("slope_x", tm.slope_x), ("slope_y", tm.slope_y)):
        np.save(tmp_path / f"{name}.npy", arr)
    cfg = config_from_dict({"grid": {"cell_size_m": CELL}})
    res = V.run_view3d(tmp_path, "Demo", cfg)
    assert res["files"] == [V.VIEW_NAME, V.RENDER_NAME]
    assert _page_data(tmp_path / V.VIEW_NAME)["title"].startswith("Demo")
    with Image.open(tmp_path / V.RENDER_NAME) as im:
        assert im.size[0] > 600 and im.size[1] > 300
