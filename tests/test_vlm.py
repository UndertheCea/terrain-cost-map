import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from terrainpath import terrain as T
from terrainpath import vlm as V
from terrainpath.config import TerrainCfg, config_from_dict
from terrainpath.semantics import FileSemantics

CELL = 0.05


def _write_candidate(folder, h):
    """A classified map of height ``h`` on disk, in a candidate folder's layout."""
    tm = T.classify(h.astype(np.float32), np.ones_like(h, bool), CELL, TerrainCfg())
    folder.mkdir(parents=True)
    for name, arr in (("ground", tm.ground), ("label", tm.label), ("field", tm.field),
                      ("slope_x", tm.slope_x), ("slope_y", tm.slope_y), ("obstacle", T.obstacle_map(tm.label))):
        np.save(folder / f"{name}.npy", arr)
    (folder / "terrain.meta.json").write_text(json.dumps({"config": {"grid.cell_size_m": CELL}}), encoding="utf-8")
    return tm


def _candidate(folder, rows=64):
    """An 8 degree slope rising east, with a 0.2 m curb halfway across."""
    r, c = np.mgrid[0:rows, 0:rows]
    h = math.tan(math.radians(8)) * c * CELL
    h[:, rows // 2:] += 0.2
    return _write_candidate(folder, h)


def _mesa(folder):
    """Flat low ground (x < 1.2 m), a 15 degree climb to x = 2 m, then a flat top to x = 4 m."""
    r, c = np.mgrid[0:40, 0:80]
    x = (c + 0.5) * CELL
    h = np.clip(x - 1.2, 0.0, 0.8) * math.tan(math.radians(15))
    return _write_candidate(folder, h)


def _reply(spec, before="Here you go:\n", after="\nDone."):
    return before + json.dumps(spec) + after


SLOPE_SPEC = {"base": 0.05,
              "terms": [{"weight": 0.05, "fn": "relu", "of": "slope", "at": 5, "why": "steep ground"}],
              "notes": "steep is worse"}


# --- The prompt and the images --------------------------------------------------------------------

def test_inputs_and_prompt(tmp_path):
    cand = tmp_path / "cand"
    _candidate(cand)
    prompt = V.make_inputs(cand, tmp_path / "out", given_dir=tmp_path / "neutral")
    for name in ("height.png", "obstacle.png"):
        with Image.open(tmp_path / "out" / name) as im:
            assert min(im.size) > 900
    assert (tmp_path / "out" / "prompt.md").read_text(encoding="utf-8") == prompt
    assert (tmp_path / "neutral" / "height.png").as_posix() in prompt
    assert "0.43 m wide and 0.7 m long" in prompt
    assert "3.2 m x 3.2 m" in prompt and "a line every 0.2 m" in prompt
    assert "x runs east" in prompt and "y runs south" in prompt
    assert "6 cm" in prompt and "20 degrees" in prompt and "at most 2.5" in prompt
    assert "not how high it is" in prompt and "brow" in prompt          # a flat top is cheap
    assert "the same function as many times as you like" in prompt
    assert "at most 100 functions in all" in prompt and "fewer is fine" in prompt
    for name in V.NAMES:
        assert f"| {name} |" in prompt
    assert "{{" not in prompt and '{"base": <number>,' in prompt


def test_prompt_states_the_length_given(tmp_path):
    cand = tmp_path / "cand"
    _candidate(cand)
    assert "0.43 m wide and 0.55 m long" in V.make_inputs(cand, tmp_path / "out", length_m=0.55)


def test_prompt_with_bare_image_names(tmp_path):
    cand = tmp_path / "cand"
    _candidate(cand)
    prompt = V.make_inputs(cand, tmp_path / "out", given_dir="")
    lines = prompt.splitlines()
    assert "- height.png: ground height, coloured by the scale beside it (metres above the lowest point), with shading lit from the north-west." in lines
    assert any(line.startswith("- obstacle.png: black") for line in lines)
    assert tmp_path.name not in prompt


# --- Reading the reply ----------------------------------------------------------------------------

def test_parse_reply_reads_a_function_out_of_surrounding_text():
    spec = V.parse_reply(_reply({
        "base": 0.1,
        "terms": [
            {"weight": 0.4, "fn": "Sigmoid", "of": "slope", "at": 12, "width": 2, "why": "steep"},
            {"weight": 0.3, "fn": "anisotropic_rbf", "x0": 10, "y0": 20, "bearing": 45, "along": 6, "across": 1},
            {"weight": 0.2, "fn": "inverse_distance", "of": "clearance", "scale": 0.5,
             "times": [{"fn": "step", "of": "height", "to": 1.5}, {"fn": "quadratic", "of": "x", "scale": 10}]},
        ],
        "notes": "the climb is worse"}))
    assert spec["base"] == 0.1 and spec["notes"] == "the climb is worse"
    a, b, c = spec["terms"]
    assert a["fn"] == "logistic" and a["width"] == 2.0 and a["why"] == "steep" and a["times"] == []
    assert b["of"] == "xy" and b["why"] == ""                       # a shape on the map needs no "of"
    assert c["power"] == 1.0                                         # default filled in
    assert c["times"][0] == {"fn": "step", "of": "height", "to": 1.5}
    assert c["times"][1]["at"] == 0.0


@pytest.mark.parametrize("bad,match", [
    ("no json here", "no JSON"),
    ({"terms": []}, "non-empty"),
    ({"terms": [{"weight": 1, "fn": "spline", "of": "slope"}]}, "unknown function"),
    ({"terms": [{"weight": 1, "fn": "gaussian_mixture", "of": "slope", "bumps": []}]}, "takes of xy"),
    ({"terms": [{"weight": 1, "fn": "relu", "of": "xy", "at": 3}]}, "takes of one of"),
    ({"terms": [{"weight": 1, "fn": "relu", "of": "roughness", "at": 3}]}, "unknown input"),
    ({"terms": [{"weight": 1, "fn": "gaussian", "at": 3, "width": 1}]}, 'needs "of"'),
    ({"terms": [{"weight": 1, "fn": "relu", "of": "slope"}]}, "needs at"),
    ({"terms": [{"weight": 1, "fn": "gaussian", "of": "xy", "x0": 1, "y0": 1, "sigma": 0}]}, "above 0"),
    ({"terms": [{"weight": 1, "fn": "gaussian", "of": "xy", "x0": 1, "y0": 1, "sigma_x": 2}]}, "does not take"),
    ({"terms": [{"weight": "high", "fn": "relu", "of": "slope", "at": 3}]}, "must be a number"),
    ({"terms": [{"weight": True, "fn": "relu", "of": "slope", "at": 3}]}, "must be a number"),
    ({"terms": [{"fn": "relu", "of": "slope", "at": 3}]}, "weight must be a number"),
    ({"terms": [{"weight": 1, "fn": "piecewise", "of": "slope", "points": [[5, 0], [2, 1]]}]}, "must increase"),
    ({"terms": [{"weight": 1, "fn": "step", "of": "slope"}]}, "from, to or both"),
    ({"terms": [{"weight": 1, "fn": "clamp", "of": "slope", "lo": 5, "hi": 5}]}, "hi must be above lo"),
    ({"terms": [{"weight": 1, "fn": "relu", "of": "slope", "at": 3,
                 "times": [{"fn": "relu", "of": "slope", "at": 1, "weight": 2}]}]}, "does not take weight"),
    ({"terms": [{"weight": 1, "fn": "relu", "of": "slope", "at": 3,
                 "times": [{"fn": "step", "of": "x", "from": 0}]}] * 51}, "102 functions; at most 100"),
])
def test_parse_reply_rejects_bad_functions(bad, match):
    with pytest.raises(ValueError, match=match):
        V.parse_reply(bad if isinstance(bad, str) else json.dumps(bad))


# --- The library ----------------------------------------------------------------------------------

E = math.e
CASES = [   # (function, input value u or point (x, y), expected)
    ({"fn": "gaussian", "of": "xy", "x0": 1, "y0": 2, "sigma": 0.5}, (1.5, 2.0), math.exp(-0.5)),
    ({"fn": "gaussian_mixture", "of": "xy", "bumps": [{"x0": 0, "y0": 0, "sigma": 1, "a": 0.5},
                                                      {"x0": 10, "y0": 0, "sigma": 1, "a": 1.0}]}, (10.0, 0.0), 1.0),
    ({"fn": "anisotropic_rbf", "of": "xy", "x0": 5, "y0": 5, "bearing": 90, "along": 4, "across": 0.5}, (9.0, 5.0), math.exp(-0.5)),
    ({"fn": "gaussian", "of": "slope", "at": 10, "width": 2}, 12.0, math.exp(-0.5)),
    ({"fn": "exponential", "of": "slope", "scale": 2}, 2.0, 1 / E),
    ({"fn": "inverse_distance", "of": "slope", "scale": 1, "power": 2}, 1.0, 0.25),
    ({"fn": "logistic", "of": "slope", "at": 10, "width": -2}, 12.0, 1 / (1 + E)),
    ({"fn": "relu", "of": "slope", "at": 10}, 13.0, 3.0),
    ({"fn": "hinge", "of": "slope", "at": 10}, 7.0, 3.0),
    ({"fn": "softplus", "of": "slope", "at": 10, "width": 1}, 10.0, math.log(2)),
    ({"fn": "tanh", "of": "slope", "at": 10, "scale": 2}, 12.0, math.tanh(1)),
    ({"fn": "step", "of": "slope", "from": 5, "to": 10}, 5.0, 1.0),
    ({"fn": "clamp", "of": "slope", "lo": 5, "hi": 15}, 10.0, 0.5),
    ({"fn": "quadratic", "of": "slope", "at": 10, "scale": 10}, 20.0, 1.0),
    ({"fn": "power", "of": "slope", "at": 5, "scale": 10, "p": 3}, 25.0, 8.0),
    ({"fn": "absolute", "of": "slope", "at": 10, "scale": 5}, 0.0, 2.0),
    ({"fn": "logarithmic", "of": "slope", "scale": 1}, E - 1, 1.0),
    ({"fn": "piecewise", "of": "slope", "points": [[0, 0], [10, 1], [20, 0.5]]}, 15.0, 0.75),
]


def _value(d, where):
    spec = V.spec_from_dict({"terms": [{"weight": 1, **d}]})
    x, y = where if isinstance(where, tuple) else (0.0, 0.0)
    u = 0.0 if isinstance(where, tuple) else where
    vals = {"x": np.array([x]), "y": np.array([y]), "slope": np.array([u]),
            "height": np.array([0.0]), "clearance": np.array([0.0])}
    return float(V.term_values(spec, vals)[0][0])


def test_every_function_in_the_library_is_checked():
    seen = {(d["fn"], "xy" if d["of"] == "xy" else "value") for d, _, _ in CASES}
    assert seen == set(V.FUNCTIONS)


@pytest.mark.parametrize("d,where,expected", CASES, ids=[f"{d['fn']}-{d['of']}" for d, _, _ in CASES])
def test_library_values(d, where, expected):
    assert _value(d, where) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_library_edges():
    assert _value({"fn": "step", "of": "slope", "from": 5, "to": 10}, 10.0) == 0.0     # to is excluded
    assert _value({"fn": "step", "of": "slope", "from": 5}, 1e9) == 1.0               # no upper bound
    assert _value({"fn": "relu", "of": "slope", "at": 10}, 7.0) == 0.0
    assert _value({"fn": "tanh", "of": "slope", "at": 10, "scale": 2}, 8.0) == 0.0
    assert _value({"fn": "clamp", "of": "slope", "lo": 5, "hi": 15}, 99.0) == 1.0
    assert _value({"fn": "piecewise", "of": "slope", "points": [[0, 0], [10, 1]]}, -5.0) == 0.0   # flat beyond
    shape = {"fn": "anisotropic_rbf", "of": "xy", "x0": 5, "y0": 5, "along": 4, "across": 0.5}
    assert _value({**shape, "bearing": 90}, (5.0, 5.5)) == pytest.approx(math.exp(-0.5))   # across an east-west axis
    assert _value({**shape, "bearing": 0}, (5.0, 9.0)) == pytest.approx(math.exp(-0.5))    # along a north-south one
    assert _value({**shape, "bearing": 45}, (7.0, 3.0)) == pytest.approx(math.exp(-0.5 * 8 / 16))  # north-east


# --- Evaluating on a map --------------------------------------------------------------------------

def test_positions_are_metres_east_and_south(tmp_path):
    cand = tmp_path / "cand"
    _candidate(cand)
    terrain = V.TerrainInputs.from_folder(cand)
    spec = V.spec_from_dict({"terms": [{"weight": 1, "fn": "gaussian", "of": "xy", "x0": 1.025, "y0": 2.525, "sigma": 0.1}]})
    cost = V.cost_raster(spec, terrain)
    assert cost.shape == (64, 64) and cost.dtype == np.float32
    assert np.unravel_index(np.argmax(cost), cost.shape) == (50, 20)    # row from y, column from x


def test_cost_at_any_point_agrees_with_the_cells(tmp_path):
    cand = tmp_path / "cand"
    _candidate(cand)
    terrain = V.TerrainInputs.from_folder(cand)
    spec = V.spec_from_dict({"terms": [{"weight": 1, "fn": "relu", "of": "height", "at": 0}]})
    cost = V.cost_raster(spec, terrain)
    r, c = 10, 5
    assert V.cost_at(spec, terrain, (c + 0.5) * CELL, (r + 0.5) * CELL) == pytest.approx(cost[r, c], abs=1e-6)
    between = V.cost_at(spec, terrain, (c + 1) * CELL, (r + 0.5) * CELL)
    assert between == pytest.approx((cost[r, c] + cost[r, c + 1]) / 2, abs=1e-6)
    pts = V.cost_at(spec, terrain, np.array([0.3, 1.1, 2.9]), np.array([0.4, 0.4, 0.4]))
    assert pts.shape == (3,) and np.all(np.diff(pts) > 0)               # the ground rises east


def test_cost_is_clamped_to_0_and_1(tmp_path):
    cand = tmp_path / "cand"
    _candidate(cand)
    terrain = V.TerrainInputs.from_folder(cand)
    high = V.spec_from_dict({"base": 0.9, "terms": [{"weight": 1, "fn": "quadratic", "of": "slope", "scale": 1}]})
    low = V.spec_from_dict({"base": 0.1, "terms": [{"weight": -5, "fn": "step", "of": "x", "from": 0}]})
    assert V.cost_raster(high, terrain).max() == 1.0 and V.cost_raster(low, terrain).max() == 0.0


def test_a_flat_top_is_cheap_after_a_costly_climb(tmp_path):
    """The case the prompt warns about: cost follows the steepness, so it drops at the brow."""
    cand = tmp_path / "cand"
    _mesa(cand)
    terrain = V.TerrainInputs.from_folder(cand)
    cost = V.cost_at(V.spec_from_dict(SLOPE_SPEC), terrain, np.array([0.5, 1.6, 2.6, 3.5]), np.full(4, 1.0))
    low, climb, top, far = cost
    assert climb > 0.45 and low == pytest.approx(0.05) and top == pytest.approx(0.05) and far == pytest.approx(0.05)
    assert terrain.at(3.5, 1.0)["height"] > terrain.at(1.6, 1.0)["height"]          # the top is higher yet cheaper


# --- Ingest and comparison ------------------------------------------------------------------------

def test_ingest_writes_cost_and_pages(tmp_path):
    cand = tmp_path / "cand"
    tm = _candidate(cand)
    out = tmp_path / "out"
    V.make_inputs(cand, out)
    cfg = config_from_dict({"grid": {"cell_size_m": CELL}})
    reply = _reply({"base": 0.05,
                    "terms": [{"weight": 0.9, "fn": "inverse_distance", "of": "clearance", "scale": 0.05, "power": 2,
                               "why": "close to the curb"},
                              {"weight": 0.05, "fn": "relu", "of": "slope", "at": 5, "why": "steep"}],
                    "notes": "the curb is worse"})
    res = V.ingest(cand, out, reply, cfg, "test")
    cost = np.load(out / "cost_vlm.npy")
    assert cost.shape == tm.label.shape and cost.min() >= 0 and cost.max() <= 1
    arr, _, _ = FileSemantics(out / "cost_vlm.npy").compute(SimpleNamespace(shape=tm.label.shape), 0)
    assert arr.shape == tm.label.shape
    assert not (out / "cost_function.json").exists()                  # no file of the function
    assert (out / "reply.txt").read_text(encoding="utf-8") == reply
    assert res["files"] == ["cost.png", "vlm_result.html", "view3d_vlm.html"]
    assert res["functions"] == 2 and res["terms"] == 2 and res["by_name"] == {"inverse_distance": 1, "relu": 1}
    with Image.open(out / "cost.png") as im:
        assert im.size == (64, 64)                                    # one pixel per cell
    result = (out / "vlm_result.html").read_text(encoding="utf-8")
    assert "functions used, of at most 100" in result and "<b>2</b>" in result
    assert result.count("data:image/png;base64,") == 3 and "the curb is worse" in result
    page = (out / "view3d_vlm.html").read_text(encoding="utf-8")
    assert '"first":"vlm"' in page and "Model's cost" in page
    assert res["mean_on_obstacles"] > 0.9 and res["mean_off_obstacles"] < res["mean_on_obstacles"]


def test_ingest_keeps_the_reply_when_it_is_malformed(tmp_path):
    cand = tmp_path / "cand"
    _candidate(cand)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="unknown function"):
        V.ingest(cand, out, '{"terms": [{"weight": 1, "fn": "wiggle", "of": "slope"}]}',
                 config_from_dict({"grid": {"cell_size_m": CELL}}), "t")
    assert (out / "reply.txt").exists() and not (out / "cost_vlm.npy").exists()


def test_compare_stats_and_sheet(tmp_path):
    cand = tmp_path / "cand"
    tm = _candidate(cand)
    obstacle = T.obstacle_map(tm.label)
    share = V.obstacle_share_grid(obstacle)
    assert share.shape == (16, 16) and abs(share.mean() - obstacle.mean()) < 1e-9
    cfg = config_from_dict({"grid": {"cell_size_m": CELL}})
    out = tmp_path / "out"
    V.make_inputs(cand, out)
    V.ingest(cand, out, _reply({"terms": [
        {"weight": 1, "fn": "hinge", "of": "clearance", "at": 0.1},
        {"weight": 0.9, "fn": "gaussian", "of": "xy", "x0": 0.1, "y0": 0.1, "sigma": 0.05}],
        "notes": "n"}), cfg, "t")
    st = V.compare_stats(cand, out)
    assert st["form"] == "function" and st["terms"] == 2 and st["functions"] == 2
    assert st["correlation_with_obstacle_share"] > 0.5 and "(0.1, 0.1)" in st["free_squares_rated_high"]

    old = tmp_path / "old"                                       # a folder from the first prompt
    V.make_inputs(cand, old)
    grid = np.clip(share * 2, 0, 1)
    np.save(old / "cost_vlm.npy", np.repeat(np.repeat(grid, 4, 0), 4, 1).astype(np.float32))
    (old / "cost_grid.json").write_text(json.dumps({"grid": grid.tolist(), "notes": "old"}), encoding="utf-8")
    st_old = V.compare_stats(cand, old)
    assert st_old["form"] == "grid" and st_old["notes"] == "old" and st_old["correlation_with_obstacle_share"] > 0.99

    page = V.save_comparison([("new", cand, out), ("old", cand, old)], tmp_path / "cmp.png")
    with Image.open(page) as im:
        assert im.size[1] > im.size[0] / 3


def test_count_functions_counts_each_use():
    spec = V.spec_from_dict({"terms": [
        {"weight": 1, "fn": "gaussian", "of": "xy", "x0": 1, "y0": 1, "sigma": 1},
        {"weight": 1, "fn": "gaussian", "of": "xy", "x0": 5, "y0": 1, "sigma": 1},
        {"weight": 1, "fn": "relu", "of": "slope", "at": 5,
         "times": [{"fn": "gaussian", "of": "xy", "x0": 3, "y0": 3, "sigma": 2}, {"fn": "step", "of": "height", "to": 1}]}]})
    assert V.count_functions(spec) == {"functions": 5, "terms": 3,
                                       "by_name": {"gaussian": 3, "relu": 1, "step": 1}}


def _run_vlm():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_vlm.py"
    spec = importlib.util.spec_from_file_location("run_vlm", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_api_request_holds_the_prompt_and_both_images(tmp_path, monkeypatch):
    R = _run_vlm()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / ".env").write_text("# a comment" + chr(10) + "OPENAI_API_KEY='sk-test'" + chr(10), encoding="utf-8")
    assert R.load_key(tmp_path / ".env") == "sk-test"
    payload = R.build_payload("the prompt", {"height.png": b"a", "obstacle.png": b"b"}, "m", "high")
    content = payload["input"][0]["content"]
    assert [c["type"] for c in content] == ["input_text", "input_text", "input_image", "input_text", "input_image"]
    assert content[0]["text"] == "the prompt" and content[1]["text"] == "height.png:"
    assert content[2]["image_url"].startswith("data:image/png;base64,") and content[2]["detail"] == "high"
    assert payload["model"] == "m" and payload["reasoning"] == {"effort": "high"} and payload["background"] is True
    assert "sk-test" not in json.dumps(payload)
    finished = {"output": [{"type": "reasoning", "summary": []},
                           {"type": "message", "content": [{"type": "output_text", "text": '{"base": 0'},
                                                           {"type": "output_text", "text": "}"}]}]}
    assert R.reply_text(finished) == '{"base": 0}' 


def test_terms_page_holds_every_term_and_they_add_up(tmp_path):
    import base64

    cand = tmp_path / "cand"
    _candidate(cand)
    out = tmp_path / "out"
    V.make_inputs(cand, out)
    reply = _reply({"base": 0.05, "terms": [
        {"weight": 0.05, "fn": "relu", "of": "slope", "at": 5, "why": "steep </script><b>x</b>"},
        {"weight": -0.02, "fn": "gaussian", "of": "xy", "x0": 1, "y0": 1, "sigma": 0.3,
         "times": [{"fn": "step", "of": "height", "to": 0.3}]}], "notes": "n"})
    res = V.ingest(cand, out, reply, config_from_dict({"grid": {"cell_size_m": CELL}}), "t")
    assert not (out / "vlm_terms.html").exists()
    page = (out / "vlm_result.html").read_text(encoding="utf-8")
    assert "__DATA__" not in page and "__SCRIPT__" not in page and "__TITLE__" not in page
    assert page.count("</script>") == 2                                # the model's text cannot close a script
    data = json.loads(page.split('<script type="application/json" id="data">')[1].split("</script>")[0])
    assert data["w"] == 64 and data["h"] == 64 and data["count"]["functions"] == 3
    assert [t["label"] for t in data["terms"]] == ["1. relu(slope)", "2. gaussian(xy) x step(height)"]
    assert data["terms"][0]["why"] == "steep </script><b>x</b>" and data["terms"][1]["stats"]["max"] <= 0
    total = np.full((64, 64), data["base"])
    for t in data["terms"]:
        q = np.frombuffer(base64.b64decode(t["q"]), np.uint8).reshape(64, 64)
        total = total + t["lo"] + q * (t["hi"] - t["lo"]) / 255
    assert np.abs(np.clip(total, 0, 1) - np.load(out / "cost_vlm.npy")).max() < 0.01


def test_batch_choice_and_gallery(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("run_vlm_batch", Path(__file__).resolve().parents[1] / "scripts" / "run_vlm_batch.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    picks = [{"candidate": f"P_r{i}", "kind": "obstacles", "detour_median": 1.2 - i / 100, "relief_m": i,
              "obstacle_share": 0.1} for i in range(5)] + [{"candidate": "P_open", "kind": "open", "obstacle_share": 0.01}]
    (tmp_path / "scan.json").write_text(json.dumps({"picked": picks}), encoding="utf-8")
    assert [c for c, _ in B.choose(tmp_path / "scan.json")] == ["P_r0", "P_r1", "P_r4", "P_open"]

    from terrainpath.vlm_gallery import write_gallery

    data = tmp_path / "data"
    cand = data / "candidates" / "Place_r0001_c0002" / "Place"
    _candidate(cand)
    out = tmp_path / "vlm"
    V.make_inputs(cand, out / "Place_r0001_c0002")
    V.ingest(cand, out / "Place_r0001_c0002", _reply(SLOPE_SPEC), config_from_dict({"grid": {"cell_size_m": CELL}}), "t")
    (out / "Place_r0003_c0004").mkdir()
    (out / "Place_r0003_c0004" / "prompt.md").write_text("p", encoding="utf-8")
    (out / "selection.txt").write_text("Place_r0001_c0002\tcluttered, detour 1.10\nPlace_r0003_c0004\topen\n", encoding="utf-8")
    page = write_gallery(out, data).read_text(encoding="utf-8")
    assert "<h2>Place</h2>" in page and "Place_r0001_c0002/cost.png" in page and "cluttered, detour 1.10" in page
    assert "1 windows with a result" in page and "no result yet" in page


def test_compare_stats_on_a_window_without_obstacles(tmp_path):
    cand = tmp_path / "cand"
    _write_candidate(cand, np.zeros((64, 64)))
    out = tmp_path / "out"
    V.make_inputs(cand, out)
    V.ingest(cand, out, _reply(SLOPE_SPEC), config_from_dict({"grid": {"cell_size_m": CELL}}), "t")
    st = V.compare_stats(cand, out)
    assert math.isnan(st["correlation_with_obstacle_share"]) and st["obstacle_share"] == 0
