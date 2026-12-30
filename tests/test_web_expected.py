"""The JavaScript of the online demo is tested against files written by the Python code. Are those files up to date?"""
import base64, importlib.util, json, zlib
from pathlib import Path
import numpy as np, pytest

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


make = load(ROOT / "tests" / "web" / "make_expected.py")


def same(a, b, where):
    """Text, shapes and counts must be equal. Other computers may round the last digit of a calculation differently."""
    if isinstance(a, dict) and "zip" in a:
        assert (a["shape"], a["type"]) == (b["shape"], b["type"]), where
        x, y = (np.frombuffer(zlib.decompress(base64.b64decode(q["zip"])), q["type"]).astype(float) for q in (a, b))
        assert np.abs(x - y).max(initial=0) <= (1 if a["type"] == "uint8" else 0.01), where
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for k in a: same(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)): same(x, y, f"{where}/{i}")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, abs=1e-3), where
    else:
        assert a == b, where


@pytest.mark.parametrize("name", make.ALL)
def test_expected_results_are_what_the_python_code_gives_now(name):
    kept = json.loads((ROOT / "tests" / "web" / "expected" / f"{name}.json").read_text("utf-8"))
    same(json.loads(json.dumps(make.ALL[name]())), kept, name)


def test_the_browser_has_the_same_helmet_classifier():
    z, j = np.load(ROOT / "models" / "helmet.npz"), json.loads((ROOT / "web" / "helmet.json").read_text("utf-8"))
    assert set(j) == set(z) == {"w", "b", "head_w", "head_b"}
    assert all(np.array_equal(np.float32(j[k]), z[k]) for k in z)
