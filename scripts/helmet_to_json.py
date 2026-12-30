"""Writes the numbers of models/helmet.npz to web/helmet.json, because a browser can't read .npz files.

    python scripts/helmet_to_json.py
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def numbers():
    z = np.load(ROOT / "models" / "helmet.npz")
    short = lambda v: float(str(np.float32(v)))          # the shortest text that gives the same 32-bit number again
    return {k: [short(v) for v in z[k]] if z[k].ndim else short(z[k]) for k in ("w", "b", "head_w", "head_b")}


if __name__ == "__main__":
    (ROOT / "web" / "helmet.json").write_text(json.dumps(numbers()) + "\n", "utf-8", newline="\n")
