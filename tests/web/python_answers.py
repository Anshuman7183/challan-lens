"""What does the Python app say about the same photos, with the same small web models?

    python scripts/build_site.py
    python tests/web/python_answers.py

Writes _site-tests/answers.json and three more photos for the browser tests. site.spec.js compares the page with it.
"""
from __future__ import annotations
import json, shutil, struct, sys
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from tvd.detect import Analyser
from tvd.pipeline import Pipeline
from tvd.rules import CameraSetup

OUT = ROOT / "_site-tests"


def answer(analyser, path):
    alerts, seen = [], []
    store = SimpleNamespace(recent_same=lambda cam, rule, plate, since: any(a["rule"] == rule and a["plate"] == plate for a in alerts),
                            add=lambda pics, **k: alerts.append(k), get=lambda i: alerts[-1])
    watched = SimpleNamespace(vehicles=lambda img: seen.extend(analyser.vehicles(img)) or seen, plate=analyser.plate)
    Pipeline(watched, store).photo(cv2.imread(str(path)), CameraSetup())
    return {"alerts": [{k: a[k] if isinstance(a[k], str) else float(a[k]) for k in ("rule", "chance", "plate", "plate_conf")} for a in alerts],
            "vehicles": [{"label": v.box.label, "score": float(v.box.score), "box": [float(q) for q in v.box.xyxy()],
                          "riders": [{"score": float(r.box.score), "no_helmet": r.no_helmet} for r in v.riders]} for v in seen]}


def turned(img, orientation, turn):
    """A photo as many phones store it: lying on its side, with a note in the file on how to turn it."""
    jpg = cv2.imencode(".jpg", cv2.rotate(img, turn), [cv2.IMWRITE_JPEG_QUALITY, 97])[1].tobytes()
    exif = b"Exif\0\0MM\0*\0\0\0\x08\0\x01" + struct.pack(">HHIHH", 0x0112, 3, 1, orientation, 0) + b"\0\0\0\0"
    return jpg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpg[2:]


def main(models=ROOT / "_downloads"):
    OUT.mkdir(exist_ok=True)
    shutil.copy(ROOT / "models" / "helmet.npz", models)
    samples = {n: ROOT / "web" / "samples" / f"{n}.jpg" for n in ("no-helmet", "weak-camera", "helmets-on")}
    clear = cv2.imread(str(samples["no-helmet"]))
    (OUT / "turned.jpg").write_bytes(turned(clear, 6, cv2.ROTATE_90_COUNTERCLOCKWISE))
    cv2.imwrite(str(OUT / "saved-as.png"), clear)
    cv2.imwrite(str(OUT / "empty-road.jpg"), np.full((480, 640, 3), (120, 125, 118), np.uint8))
    a = Analyser(models)
    answers = {n: answer(a, p) for n, p in {**samples, "turned": OUT / "turned.jpg", "saved-as": OUT / "saved-as.png",
                                            "empty-road": OUT / "empty-road.jpg"}.items()}
    (OUT / "answers.json").write_text(json.dumps(answers, indent=1) + "\n", "utf-8")
    return answers


if __name__ == "__main__":
    for name, a in main().items():
        print(name, [(x["rule"], round(x["chance"], 3), x["plate"], round(x["plate_conf"], 3)) for x in a["alerts"]])
