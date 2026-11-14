import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from terrainpath.config import Config, config_hash, config_to_dict, load_config, rng_for

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs" / "default.yaml"
DEV = ROOT / "configs" / "dev_joshimath.yaml"


def _write(tmp_path, data, name="o.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data))
    return p


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and v:
            out.update(_flat(v, key))
        else:
            out[key] = v
    return out


def test_default_yaml_equals_builtin():
    a = _flat(config_to_dict(load_config(DEFAULT)))
    b = _flat(config_to_dict(Config()))
    assert a == b
    # the YAML file itself lists every key (nothing silently defaulted)
    assert _flat(yaml.safe_load(DEFAULT.read_text())).keys() == b.keys()


def test_dev_override():
    cfg = load_config(DEFAULT, DEV)
    assert cfg.site.crop_m == (8800.0, 9800.0, 10080.0, 11080.0)
    assert cfg.dataset.split.train == ("Joshimath",)
    exp = config_to_dict(Config())
    exp["site"]["crop_m"] = [8800.0, 9800.0, 10080.0, 11080.0]
    exp["dataset"]["split"]["train"] = ["Joshimath"]
    assert config_to_dict(cfg) == exp


@pytest.mark.parametrize("data,key", [
    ({"bogus": 1}, "bogus"),
    ({"belief": {"alpah": 0.2}}, "belief.alpah"),
    ({"expert": {"smooth": {"nope": 1}}}, "expert.smooth.nope"),
])
def test_unknown_keys(tmp_path, data, key):
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        load_config(DEFAULT, _write(tmp_path, data))


@pytest.mark.parametrize("data,key", [
    ({"belief": {"alpha": 1.0}}, "belief.alpha"),
    ({"grid": {"cell_size_m": -0.1}}, "grid.cell_size_m"),
    ({"semantics": {"provider": "magic"}}, "semantics.provider"),
    ({"semantics": {"provider": "file"}}, "semantics.file_path"),
    ({"fusion": {"presets": {"shortest": [1, 1]}}}, "shortest"),
    ({"expert": {"detour_bins": [1.5, 1.2]}}, "detour_bins"),
    ({"expert": {"smooth": {"strengths": [0.1, 0.2]}}}, "strengths"),
    ({"dataset": {"split": {"train": ["A"], "val": ["A"]}}}, "dataset.split"),
    ({"site": {"crop_m": [10, 10, 5, 20]}}, "site.crop_m"),
    ({"scale": {"xy": "big"}}, "scale.xy"),
    ({"viz": {"cost_preview_preset": "nope"}}, "viz.cost_preview_preset"),
    ({"kart": {"max_slope_deg": 90}}, "kart.max_slope_deg"),
])
def test_out_of_range(tmp_path, data, key):
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        load_config(DEFAULT, _write(tmp_path, data))


def test_preview_shortest_ok(tmp_path):
    cfg = load_config(DEFAULT, _write(tmp_path, {"viz": {"cost_preview_preset": "shortest"}}))
    assert cfg.viz.cost_preview_preset == "shortest"


def test_immutable_and_hashable():
    cfg = load_config(DEFAULT)
    with pytest.raises(Exception):
        cfg.seed = 3
    with pytest.raises(Exception):
        cfg.belief.alpha = 0.5
    assert cfg.fusion.preset("balanced") == (4.0, 4.0)
    hash(cfg)


def test_config_hash(tmp_path):
    base = load_config(DEFAULT)
    other = load_config(DEFAULT, _write(tmp_path, {"belief": {"alpha": 0.2}}))
    pre = ["belief"]
    assert config_hash(base, pre) == config_hash(load_config(DEFAULT), pre)
    assert config_hash(base, pre) != config_hash(other, pre)
    assert config_hash(base, ["geometry"]) == config_hash(other, ["geometry"])
    assert config_hash(base, ["belief", "seed"]) != config_hash(base, ["belief"])
    seeded = load_config(DEFAULT, _write(tmp_path, {"seed": 5}, "s.yaml"))
    assert config_hash(base, ["seed"]) != config_hash(seeded, ["seed"])
    assert len(config_hash(base, pre)) == 16


def _draw(*args):
    return rng_for(*args).random(5)


def test_rng_for_deterministic_and_sensitive():
    a = _draw(0, "S", 1, "st")
    assert np.array_equal(a, _draw(0, "S", 1, "st"))
    for args in [(1, "S", 1, "st"), (0, "T", 1, "st"), (0, "S", 2, "st"), (0, "S", 1, "su")]:
        assert not np.array_equal(a, _draw(*args))
    assert np.array_equal(_draw(0, "S", None, "st"), _draw(0, "S", "None", "st"))


def test_rng_independent_of_pythonhashseed():
    code = ("from terrainpath.config import rng_for;"
            "print(rng_for(7,'Joshimath',3,'expert').random(4).tolist())")
    outs = []
    for hs in ("1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                           capture_output=True, text=True, check=True)
        outs.append(r.stdout.strip())
    assert outs[0] == outs[1]
    assert outs[0] == str(rng_for(7, "Joshimath", 3, "expert").random(4).tolist())
