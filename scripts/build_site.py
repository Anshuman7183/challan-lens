"""Puts the website of the online demo together in the folder _site.

    python scripts/build_site.py
    node tests/web/serve.js _site 4173          (then open http://localhost:4173)

It copies the web folder and downloads the four web models from this project's release web-models-v1 and
onnxruntime-web from npm. Every download must have the expected SHA-256 fingerprint. The big files are packed with
gzip, and files.json tells the page their size and fingerprint. Uses only Python's standard library.
"""
from __future__ import annotations
import gzip, hashlib, io, json, shutil, sys, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from get_models import RELEASES, Problem, get

ROOT = Path(__file__).resolve().parent.parent
SITE, KEEP = ROOT / "_site", ROOT / "_downloads"
MODELS = {     # name: SHA-256 fingerprint
    "features.onnx": "2acd1f53ff3f10abefbecd4d5a4dc9af3b207537e7e724d4f7c235b7712e6894",
    "plate_finder.onnx": "e1c9a195fb5d144421e53cbee2d3fb70cab81a79dff4df7032ea645d6254418b",
    "plate_ocr.onnx": "6dccf42d18d00abb97901c293e79ef8d712f33c822f2379c1fe7bd9a5c04319e",
    "road_users.onnx": "d24b7bf5cf1670de5a8c249d0bd0a08e9c461a448db0f29ce21bae144041a7b6",
}
NPM = "https://registry.npmjs.org/onnxruntime-web/-"
PACKAGE = {"onnxruntime-web-1.31.1.tgz": "bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c"}
ENGINE = {     # the two files of the package that the page uses
    "ort.wasm.bundle.min.mjs": "51bd7168175767324ab0acfcfc4ca94a096a3826e3ebac9ccc4f195eb865f8dd",
    "ort-wasm-simd-threaded.wasm": "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d",
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def engine(package: bytes) -> dict[str, bytes]:
    """The files of onnxruntime-web that the page needs, checked one by one."""
    out = {}
    with tarfile.open(fileobj=io.BytesIO(package)) as t:
        for name, want in ENGINE.items():
            out[name] = t.extractfile(f"package/dist/{name}").read()
            if sha(out[name]) != want:
                raise Problem(f"{name}: this is not the expected file.")
    return out


def packed(data: bytes) -> bytes:
    return gzip.compress(data, 9, mtime=0)              # without the time, the same file always gives the same bytes


def build(site: Path = SITE, keep: Path = KEEP) -> dict:
    keep.mkdir(parents=True, exist_ok=True)
    for files, base in ((MODELS, f"{RELEASES}/web-models-v1"), (PACKAGE, NPM)):
        for name, want in files.items():
            print(f"{name}: {get(name, want, keep, base)}")
    if site.exists():
        shutil.rmtree(site)
    shutil.copytree(ROOT / "web", site, ignore=shutil.ignore_patterns("helmet.json"))
    for name in ("LICENSE", "NOTICE"):
        shutil.copy(ROOT / name, site / f"{name}.txt")
    parts = engine((keep / "onnxruntime-web-1.31.1.tgz").read_bytes())
    (site / "engine").mkdir()
    (site / "engine" / "ort.wasm.bundle.min.mjs").write_bytes(parts["ort.wasm.bundle.min.mjs"])
    # A browser may keep worker.js for 10 minutes. If a file changes its meaning, give it a new name here and in worker.js.
    # Then old code stops with a message instead of giving a wrong answer. That is why "helmet" became "helmet_parts".
    big = {"engine": parts["ort-wasm-simd-threaded.wasm"], "helmet_parts": (ROOT / "web" / "helmet.json").read_bytes(),
           **{Path(n).stem: (keep / n).read_bytes() for n in MODELS}}
    (site / "big").mkdir()
    listed = {}
    for name, data in big.items():
        z = packed(data)
        (site / "big" / f"{name}.gz").write_bytes(z)
        listed[name] = {"url": f"big/{name}.gz", "size": len(z), "sha256": sha(z)}
    (site / "files.json").write_text(json.dumps(listed, indent=1) + "\n", "utf-8")
    return listed


if __name__ == "__main__":
    try:
        files = build()
    except Problem as e:
        sys.exit(str(e))
    total = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
    print(f"The first check downloads {sum(f['size'] for f in files.values()) / 1e6:.1f} MB. The whole site has {total / 1e6:.1f} MB.")
