"""Writes what the Python app answers for drawn pictures and random numbers. The JavaScript tests must get the same.

    python tests/web/make_expected.py

Run it again after a change in tvd/, then make the JavaScript in web/ agree. tests/test_web_expected.py fails until
the files are up to date.
"""
from __future__ import annotations
import base64, json, sys, zlib
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from open_image_models.detection.core.yolo_v9.preprocess import preprocess
from tvd import detect, pipeline, plate_ocr as ocr
from tvd.detect import Box, Rider, Vehicle
from tvd.rules import CameraSetup


def pack(a):
    """A picture or a list of numbers, small enough for git."""
    a = np.ascontiguousarray(a)
    if a.dtype != np.uint8:
        a = a.astype(np.float32)
    return {"shape": list(a.shape), "type": a.dtype.name, "zip": base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()}


def few(a, n=400):
    """A sample of a long list, spread over all of it."""
    a = np.asarray(a).ravel()
    return pack(a[:: max(1, len(a) // n) | 1])


def noise(r, h, w, c=3):
    return r.integers(0, 256, (h, w, c), np.uint8)


def drawn_plate(lines, w, h, slope=0.0, dirt=0, ink=25, paper=235):
    """An invented number plate, drawn by the computer."""
    img = np.full((h, w, 3), paper, np.uint8)
    cv2.rectangle(img, (1, 1), (w - 2, h - 2), (60, 60, 60), 1)
    step = h / len(lines)
    for i, t in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        s = min(0.84 * w / tw, 0.62 * step / th)
        x, y = int((w - tw * s) / 2), int(step * (i + 0.5) + th * s / 2)
        cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, (ink, ink, ink), max(1, round(3 * s)), cv2.LINE_AA)
    if dirt:
        img = np.clip(img + np.random.default_rng(1).normal(0, dirt, (h, w, 1)), 0, 255).astype(np.uint8)
    if slope:
        m = np.float32([[1, 0, 0], [slope, 1, max(0, -slope * w)]])
        img = cv2.warpAffine(img, m, (w, h + int(abs(slope) * w)), borderValue=(110, 120, 115))
    return img


def pictures():
    r = np.random.default_rng(3)
    out = {"resize": [], "filters": [], "shear": [], "letterbox": []}
    sizes = {"linear": [(23, 31, 48, 19), (17, 26, 40, 33), (40, 30, 30, 48), (24, 36, 18, 12), (9, 50, 50, 60)],
             "area": [(33, 47, 20, 17), (40, 60, 30, 20), (45, 30, 10, 15), (20, 25, 63, 41), (50, 12, 24, 21), (31, 31, 31, 12)],
             "cubic": [(9, 14, 42, 27), (12, 20, 60, 36)]}
    flags = {"linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC}
    for how, all_ in sizes.items():
        for h, w, nw, nh in all_:
            img = noise(r, h, w)
            out["resize"].append({"how": how, "img": pack(img), "w": nw, "h": nh,
                                  "out": pack(cv2.resize(img, (nw, nh), interpolation=flags[how]))})
    for img in (noise(r, 21, 34), drawn_plate(["MH 12", "AB 1234"], 60, 40)):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        b = cv2.GaussianBlur(g, (3, 3), 0)
        out["filters"].append({"img": pack(img), "gray": pack(g), "blur": pack(b),
                               "sobel": pack(cv2.Sobel(b.astype(np.float32), cv2.CV_32F, 1, 0))})
    for k in (-0.6, -0.225, 0.05, 0.35):
        for img, border in ((noise(r, 20, 30), cv2.BORDER_REPLICATE), (r.random((20, 30), np.float32) * 200, cv2.BORDER_CONSTANT)):
            pad = int(abs(k) * 30) + 1
            m = np.float32([[1, 0, 0], [k, 1, pad if k < 0 else 0]])
            out["shear"].append({"img": pack(img), "k": k, "pad": pad if k < 0 else 0, "h": 20 + pad,
                                 "replicate": border == cv2.BORDER_REPLICATE,
                                 "out": pack(cv2.warpAffine(img, m, (30, 20 + pad), borderMode=border))})
    for h, w in ((30, 47), (61, 40), (37, 64), (48, 48)):
        img = noise(r, h, w)
        x, (ratio, _), (dw, dh) = preprocess(img, 64)
        out["letterbox"].append({"img": pack(img), "size": 64, "ratio": ratio, "dw": dw, "dh": dh,
                                 "out": pack(np.rint(x[0][::-1].transpose(1, 2, 0) * 255).astype(np.uint8))})
    return out


def box(b): return [*map(float, b.xyxy()), b.label, float(b.score)]


def crowd(r):
    """A made-up street: some two-wheelers and cars, with people on, next to and behind them."""
    boxes = []
    for _ in range(r.integers(1, 4)):
        x, y, s = r.uniform(50, 900), r.uniform(200, 500), r.uniform(40, 200)
        label = str(r.choice(["motorcycle", "motorcycle", "motorcycle", "bicycle", "car", "truck"]))
        boxes.append(Box(x, y, x + s, y + s * r.uniform(0.8, 1.6), label, r.uniform(0.35, 1)))
        for _ in range(r.integers(0, 5)):
            w, h = s * r.uniform(0.3, 0.9), s * r.uniform(0.3, 2.2)
            px, foot = x + s * r.uniform(-0.3, 0.9), y + s * r.uniform(0.2, 1.5)
            boxes.append(Box(px, foot - h, px + w, foot, "person", r.uniform(0.35, 1)))
    return [Box(*(round(float(v), 1) for v in b.xyxy()), b.label, round(float(b.score), 3)) for b in boxes]


def riders():
    r = np.random.default_rng(5)
    out = []
    for _ in range(150):
        boxes = crowd(r)
        vs = detect.seat_riders(boxes)
        out.append({"boxes": [box(b) for b in boxes], "heads": [list(map(float, detect.head_box(b))) for b in boxes],
                    "vehicles": [[boxes.index(v.box), [boxes.index(q.box) for q in v.riders]] for v in vs]})
    return out


class Fake:
    """Stands in for a model: remembers what it was given and answers with numbers anyone can calculate again."""
    def __init__(self, answer): self.answer = answer

    def run(self, _, feed):
        self.x = next(iter(feed.values()))
        return self.answer(self.x)


def wave(*shape, k=0.37): return np.sin(np.arange(np.prod(shape)) * k).reshape(shape).astype(np.float32)


def models():
    """What each model is given for a picture, and what is made of its answer."""
    r = np.random.default_rng(7)
    out = {}
    img = noise(r, 37, 53)

    road = detect.RoadUsers.__new__(detect.RoadUsers)
    kinds = np.round(r.normal(-3, 1.6, (1, 60, 80)), 3).astype(np.float32)
    where = np.round(r.uniform(0.1, 0.6, (1, 60, 4)), 4).astype(np.float32)
    where[0, 40:] = np.round(where[0, :20] + r.uniform(-0.01, 0.01, (20, 4)), 4)      # some are the same thing twice
    kinds[0, :, [0, 2, 3, 7]] += 2.5
    kinds[0, 30:40] = -6
    kinds[0, 30:40, 3] = np.linspace(-1.2, 0.2, 10)                                   # around the lowest score, 0.35
    road.s = Fake(lambda x: [kinds, where])
    out["road"] = {"img": pack(img), "logits": pack(kinds), "boxes": pack(where),
                   "out": [box(b) for b in road(img)], "given": few(road.s.x)}

    helmet = detect.HelmetCheck.__new__(detect.HelmetCheck)
    helmet.s, helmet.name = Fake(lambda x: [wave(len(x), 82, 384)]), "x"
    helmet.w, helmet.b, helmet.head_w, helmet.head_b = wave(384, k=0.11), -0.4, wave(384, k=0.23) / 9, 0.3
    img = noise(r, 150, 260)
    people = [Box(5, 20, 95, 149, "person", .9), Box(100, 30, 140, 102, "person", .9), Box(140, 0, 220, 140, "person", .9),
              Box(150, 9.5, 259, 148.2, "person", .9), Box(-3, 1.5, 50, 140, "person", .9), Box(212, 20, 258, 146, "person", .9)]
    out["helmet"] = {"img": pack(img), "riders": [box(b) for b in people], "out": helmet(img, people), "given": few(helmet.s.x)}

    # From the parts to the answer. Each case: [part, how much it looks like a head, how much like no helmet]. The other parts say no.
    helmet.head_w, helmet.w = np.eye(2, 384)
    out["look"] = []
    for case in ([[40, 3, 2]], [[10, 12, 3], [11, 30, -2], [20, 7, 1]], [[0, 5, 1], [80, 5, -1]], [[p, 6, 1.5] for p in (30, 31, 32, 39, 40, 41, 48, 49, 50)]):
        parts = np.zeros((81, 384), np.float32)
        parts[:, 0] = -10
        for p, head, bare in case:
            parts[p, :2] = head, bare
        out["look"].append({"parts": case, "out": [float(v) for v in helmet.look(parts)]})

    finder = detect.PlateFinder.__new__(detect.PlateFinder)
    from open_image_models.detection.core.yolo_v9.inference import YoloV9Detector
    d = YoloV9Detector.__new__(YoloV9Detector)
    d.conf_thresh, d.class_labels, d.img_size, d.batch_size = 0.3, {0: "License Plate"}, (384, 384), 1
    d.input_name, d.output_name = "images", "output0"
    rows = np.float32([[0, 100.5, 120.2, 190.7, 170.1, 0, 0.45], [0, 33.3, 150.9, 99.1, 180.6, 0, 0.81], [0, 1, 80, 9, 90, 0, 0.2]])
    d.model = Fake(lambda x: [rows.copy()])
    finder.d = d
    img = noise(r, 44, 71)
    out["finder"] = {"img": pack(img), "rows": rows.tolist(), "out": finder(img), "given": few(d.model.x)}
    return out


def plates():
    out = []
    for lines, w, h, slope, dirt in ((["MH 12", "AB 1234"], 100, 70, 0, 0), (["KA 01", "HH 9876"], 64, 46, 0.18, 0),
                                     (["TN 00 CL", "1234"], 150, 110, -0.25, 0), (["DL 1 CS 1234"], 130, 60, 0.3, 0),
                                     (["22 BH 1234 AA"], 120, 52, 0, 0), (["UP 32", "KL 4567"], 40, 28, 0.1, 0),
                                     (["RJ 14", "CD 5678"], 110, 76, 0, 70), (["GJ 05", "RS 1357"], 110, 76, 0, 18)):
        img = drawn_plate(lines, w, h, slope, dirt)
        flat, edges, rows = ocr.level(img)
        a, c, b, middle = ocr.text_rows(rows)
        top, bottom = flat[a:c], flat[c:b]
        reader = ocr.PlateReader.__new__(ocr.PlateReader)
        looks = [reader._prep(img), *reader._more_looks(img)]
        out.append({"lines": lines, "img": pack(img), "flat": pack(flat), "edges": few(edges), "rows": pack(rows),
                    "text": [a, c, b, middle], "full": pack(ocr.side_by_side(top, bottom, True)),
                    "tight": pack(ocr.side_by_side(ocr._trim(top, edges[a:c]), ocr._trim(bottom, edges[c:b]), False)),
                    "looks": [few(x, 1200) for x in looks]})
    return out


def answer(r, text, sure):
    """What the text model could give for this text: for each step a few likely characters. The others share the rest."""
    steps = []
    for ch in text:
        k = ocr.CHARS.index(ch)
        if steps and steps[-1][0][0] == k or r.random() < 0.6:
            steps.append([[0, 0.95]])
        for _ in range(r.integers(1, 3)):
            p = round(float(r.uniform(sure, 0.99)), 3)
            twin = {"O": "D", "D": "O", "0": "O", "1": "I", "8": "B", "5": "S", "2": "Z", "Y": "V", "V": "Y"}.get(ch.upper())
            other = ocr.CHARS.index(twin) if twin and r.random() < 0.8 else int(r.integers(1, 63))
            step = [[k, p], [0, round((1 - p) * 0.3, 3)]]
            if other not in (0, k):
                step.append([other, round((1 - p) * float(r.uniform(0.2, 0.6)), 3)])
            steps.append(step)
    return steps[:40] + [[[0, 0.97]]] * (40 - len(steps))


def spread(steps):
    p = np.zeros((len(steps), len(ocr.CHARS)), np.float32)
    for row, step in zip(p, steps):
        row[:] = (1 - sum(v for _, v in step)) / (len(row) - len(step))
        for k, v in step:
            row[k] = v
    return p


def read(q): return [q.text, float(q.confidence), bool(q.valid), q.raw]


def texts():
    r = np.random.default_rng(11)
    L, D = "ABCDEFGHJKLMNPRSTUVWXYZ", "0123456789"
    some = lambda s, n: "".join(r.choice(list(s), n))
    out = {"decode": [], "odisha": [], "combine": [], "format": []}
    for i in range(130):
        state = "DD" if i % 5 == 0 else str(r.choice(sorted(ocr.STATES)))
        t = state + some(D, r.integers(1, 3)) + some(L, r.integers(0, 4)) + some(D, 4)
        if i % 9 == 1:
            t = some(D, 2) + "BH" + some(D, 4) + some("ABC", 2)
        if i % 6 == 2:
            t = str(r.choice(["IND", "I", ""])) + t + str(r.choice(["IND", "J", ""]))
        if i % 10 == 3:
            t = t[:-1] + str(r.choice(["O", "I", "B", ""]))
        if i % 17 == 4:
            t = t[:3]
        if i % 23 == 5:                                   # only a real state code tells these apart
            t = str(r.choice(["R8H2111F", "S1H2357U", "0YBH8296", "M78H7971N"]))
        steps = answer(r, t.lower() if i % 7 == 0 else t, float(r.choice([0.35, 0.6, 0.9])))
        skip = 1.0 if i % 4 else 0.5
        out["decode"].append({"steps": steps, "skip": skip, "out": read(ocr.decode(spread(steps), skip))})
    for t in ("DD01C1234", "DD3AB1234", "DD02AB1234"):       # so clear that the first letters must stay DD
        steps = [s for ch in t for s in ([[ocr.CHARS.index(ch), 0.97], [0, 0.03]], [[0, 0.97]])]
        out["decode"].append({"steps": steps, "skip": 1.0, "out": read(ocr.decode(spread(steps)))})
    for t, district in (("DD05AB1234", "05"), ("DD01C1234", "01"), ("DD3AB1234", "03")):
        steps = answer(r, t, 0.55)
        out["odisha"].append({"steps": steps, "district": district, "out": pack(ocr.odisha_or_daman(spread(steps), district))})
    for _ in range(25):
        names = [some(L, 2) + "12" + some(D, 4) for _ in range(3)]
        reads = [ocr.PlateRead(str(r.choice(names)), round(float(r.random()), 3), bool(r.random() < 0.7), "RAW") for _ in range(r.integers(1, 9))]
        out["combine"].append({"reads": [read(q) for q in reads], "out": read(ocr.combine(reads))})
    for t in ["MH12AB1234", "DL1CS1234", "22BH1234AA", "KA011234", "XX12AB1234", "MH12AB123", "27A11517", "", "22BH1234IO",
              "DD3A1234", "MH12ABCD1234", "mh12ab1234", "MH12AB1234 "]:
        out["format"].append([t, ocr.is_valid_plate(t), ocr.pretty(t)])
    return out


def photos():
    """The photo rules, with made-up vehicles and plate readings."""
    r = np.random.default_rng(13)
    out = []
    for _ in range(80):
        vs, got = [], {}
        for i in range(r.integers(0, 4)):
            v = Vehicle(Box(10 * i, 0, 10 * i + 9, 9, str(r.choice(["motorcycle", "motorcycle", "car"])), .9))
            for _ in range(r.integers(0, 5)):
                chance = None if r.random() < 0.2 else round(float(r.choice([r.random(), r.uniform(0.8, 0.9), 0.85])), 4)
                v.riders.append(Rider(Box(0, 0, 5, 9, "person", round(float(r.uniform(0.35, 1)), 4)), chance))
            vs.append(v)
            conf = round(float(r.choice([r.random(), r.uniform(0.45, 0.55), 0.5])), 4)
            text = str(r.choice(["MH12AB1234", "KA01HH9876"]))
            got[id(v.box)] = None if r.random() < 0.2 else (ocr.PlateRead(text, conf, bool(r.random() < 0.85), text), None)
        alerts, asked = [], []

        def plate(img, b): asked.append(b); return got[id(b)]
        store = SimpleNamespace(recent_same=lambda cam, rule, plate, since: any(a["rule"] == rule and a["plate"] == plate for a in alerts),
                                add=lambda pics, **k: alerts.append(k), get=lambda i: alerts[-1])
        pipe = pipeline.Pipeline(SimpleNamespace(vehicles=lambda img: vs, plate=plate), store)
        pipe.photo(np.zeros((20, 40, 3), np.uint8), CameraSetup())
        out.append({"vehicles": [{"label": v.box.label, "riders": [[q.box.score, q.no_helmet] for q in v.riders],
                                  "plate": got[id(v.box)] and read(got[id(v.box)][0])} for v in vs],
                    "alerts": [[a["rule"], float(a["chance"]), a["plate"], float(a["plate_conf"])] for a in alerts],
                    "plates looked for": len(asked)})
    return out


ALL = {"pictures": pictures, "riders": riders, "models": models, "plates": plates, "texts": texts, "photos": photos}

if __name__ == "__main__":
    for name, make in ALL.items():
        f = HERE / "expected" / f"{name}.json"
        f.write_text(json.dumps(make(), separators=(",", ":")) + "\n", "utf-8", newline="\n")
        print(f"{f.name}: {f.stat().st_size // 1024} KB")
