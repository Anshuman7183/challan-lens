"""Finds vehicles, riders, helmets and plates in one picture."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLES = {"car", "motorcycle", "bus", "truck"}


def session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    score: float

    @property
    def w(self): return self.x2 - self.x1
    @property
    def h(self): return self.y2 - self.y1
    @property
    def foot(self): return (self.x1 + self.x2) / 2, self.y2
    def xyxy(self): return self.x1, self.y1, self.x2, self.y2


@dataclass
class Rider:
    box: Box
    no_helmet: float | None      # chance of no helmet; None if the head is too small to judge
    head: tuple | None = None    # where the helmet check saw the head (x1, y1, x2, y2); None if it was not judged


@dataclass
class Vehicle:
    box: Box
    riders: list[Rider] = field(default_factory=list)


def iou(a: Box, b: Box) -> float:
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a.w * a.h + b.w * b.h - w * h)


def crop(img, box, pad=0.0):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(W, x2 + px)), int(min(H, y2 + py))
    return img[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]


def head_box(b: Box):
    """Where the head sits in a rider's box. The helmet model was trained on exactly this crop."""
    s = max(min(b.h * 0.42, b.w * 1.15), 12)
    cx = (b.x1 + b.x2) / 2
    return cx - s / 2, b.y1 - 0.06 * s, cx + s / 2, b.y1 + 0.94 * s


class RoadUsers:
    """D-FINE small, trained on COCO (Apache-2.0)."""
    def __init__(self, path, threads=4):
        self.s = session(path, threads)

    def __call__(self, img, min_score=0.35) -> list[Box]:
        H, W = img.shape[:2]
        x = cv2.cvtColor(cv2.resize(img, (640, 640)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        logits, boxes = self.s.run(None, {"pixel_values": x.transpose(2, 0, 1)[None]})
        p = 1 / (1 + np.exp(-logits[0]))
        out = []
        for (cx, cy, w, h), c, s in zip(boxes[0], p.argmax(1), p.max(1)):
            if s >= min_score and int(c) in COCO:
                out.append(Box((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H,
                               COCO[int(c)], float(s)))
        out.sort(key=lambda b: -b.score)
        keep = []
        for b in out:                                   # drop doubles, e.g. one lorry seen as truck and bus
            if not any((k.label == b.label or {k.label, b.label} <= VEHICLES) and iou(k, b) > 0.7 for k in keep):
                keep.append(b)
        return keep


class HelmetCheck:
    """DINOv2-small picture features (Apache-2.0) and two small classifiers trained for this project.

    The features describe 9 x 9 small parts of the crop. The first classifier says which parts show the head, the
    second one looks only at those parts. So a head that is small, or not in the middle, is not mixed up with the
    shoulders and the road around it.
    """
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)
    MIN_HEAD = 40     # pixels. Below this too many heads are judged wrongly (see README, "How good is it")
    PARTS = 9         # the crop is 126 pixels wide and one part is 14
    SIZE = 3.5        # the head is about this many times as wide as its parts are spread out (measured on drawn boxes)

    def __init__(self, feat_path, clf_path, threads=2):
        self.s = session(feat_path, threads)
        self.name = self.s.get_inputs()[0].name
        z = np.load(clf_path)
        self.w, self.b, self.head_w, self.head_b = z["w"], float(z["b"]), z["head_w"], float(z["head_b"])

    def parts(self, crops):
        """384 numbers for each of the 81 parts of each crop."""
        x = [cv2.cvtColor(cv2.resize(c, (126, 126), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for c in crops]
        x = (np.stack(x).astype(np.float32) / 255 - self.MEAN) / self.STD
        return self.s.run(None, {self.name: x.transpose(0, 3, 1, 2)})[0][:, 1:]

    def look(self, parts):
        """For one crop: the chance of no helmet, and the middle and size of the head as fractions of the crop."""
        share = np.exp(np.minimum(parts.astype(np.float64) @ self.head_w + self.head_b, 8))
        share /= share.sum()
        chance = 1 / (1 + np.exp(-(share @ parts @ self.w + self.b)))
        y, x = (np.mgrid[:self.PARTS, :self.PARTS].reshape(2, -1) + 0.5) / self.PARTS
        cx, cy = share @ x, share @ y
        spread = np.sqrt(share @ ((x - cx) ** 2 + (y - cy) ** 2))
        return float(chance), cx, cy, min(max(self.SIZE * spread, 0.25), 1.0)

    def __call__(self, img, riders: list[Box]) -> list[tuple | None]:
        """For each rider (chance of no helmet, where the head is), or None if the head can't be judged."""
        out: list[tuple | None] = [None] * len(riders)
        todo = []
        for i, r in enumerate(riders):
            hb = head_box(r)
            # A head cut off by the edge of the picture can't be judged either.
            if hb[2] - hb[0] >= self.MIN_HEAD and r.y1 > 1:
                todo.append((i, hb))
        if todo:
            H, W = img.shape[:2]
            for (i, hb), p in zip(todo, self.parts([crop(img, hb) for _, hb in todo])):
                chance, cx, cy, size = self.look(p)
                x1, y1, x2, y2 = max(0, hb[0]), max(0, hb[1]), min(W, hb[2]), min(H, hb[3])
                x, y, w, h = x1 + cx * (x2 - x1), y1 + cy * (y2 - y1), size * (x2 - x1), size * (y2 - y1)
                out[i] = chance, tuple(float(v) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        return out


class PlateFinder:
    """YOLOv9-tiny plate detector from open-image-models (MIT)."""
    def __init__(self, path):
        from open_image_models.detection.core.yolo_v9.inference import YoloV9Detector
        self.d = YoloV9Detector(str(path), ["License Plate"], conf_thresh=0.3, providers=["CPUExecutionProvider"])

    def __call__(self, img):
        """Returns the best plate as (x1, y1, x2, y2, score), or None."""
        if min(img.shape[:2]) < 16:
            return None
        r = self.d.predict(img)
        if not r:
            return None
        b = max(r, key=lambda q: q.confidence)
        q = b.bounding_box
        return q.x1, q.y1, q.x2, q.y2, float(b.confidence)


def _real_riders(v: Vehicle) -> list[Rider]:
    """Drop the same person found twice, and people standing behind the bike."""
    keep: list[Rider] = []
    for r in sorted(v.riders, key=lambda r: -r.box.score):
        b, h = r.box, head_box(r.box)
        size, cx, cy = h[2] - h[0], (h[0] + h[2]) / 2, (h[1] + h[3]) / 2
        ok = True
        for k in keep:
            q, g = k.box, head_box(k.box)
            s2 = g[2] - g[0]
            apart = np.hypot(cx - (g[0] + g[2]) / 2, cy - (g[1] + g[3]) / 2) / min(size, s2)
            shared = max(0, min(b.x2, q.x2) - max(b.x1, q.x1)) * max(0, min(b.y2, q.y2) - max(b.y1, q.y1))
            inside = shared / min(b.w * b.h, q.w * q.h)
            if apart < 0.35 or (apart < 0.6 and inside > 0.8):
                ok = False                                  # the same person again
        if keep:
            main = keep[0].box                              # everyone on one bike is about the same distance away
            if not 0.55 < b.h / main.h < 1.6 or b.score < 0.45:
                ok = False
        if ok:
            keep.append(r)
    return keep


def seat_riders(boxes: list[Box]) -> list[Vehicle]:
    """Put each person on the motorcycle they are sitting on."""
    vehicles = [Vehicle(b) for b in boxes if b.label in VEHICLES]
    motos = [v for v in vehicles if v.box.label == "motorcycle"]
    others = [b for b in boxes if b.label == "bicycle"]
    for p in (b for b in boxes if b.label == "person"):
        best, score = None, 0.0
        for v in motos + [Vehicle(b) for b in others]:
            m = v.box
            ox = min(p.x2, m.x2) - max(p.x1, m.x1)
            across = ox / max(p.w, 1)
            sits = m.y1 + 0.25 * m.h <= p.y2 <= m.y2 + 0.12 * m.h      # feet are at the bike, not below it
            above = p.y1 < m.y1 + 0.25 * m.h                           # head is above the bike
            similar = 0.35 < p.h / max(m.h, 1) < 2.8
            if across > 0.5 and sits and above and similar and across * p.score > score:
                best, score = v, across * p.score
        if best is not None:
            best.riders.append(Rider(p, None))
    for v in motos:
        v.riders = _real_riders(v)
    return vehicles


class Analyser:
    """Everything needed to understand one picture."""
    def __init__(self, models: str | Path, threads=4):
        from .plate_ocr import PlateReader
        m = Path(models)
        self.road = RoadUsers(m / "road_users.onnx", threads)
        self.helmet = HelmetCheck(m / "features.onnx", m / "helmet.npz", threads)
        self.finder = PlateFinder(m / "plate_finder.onnx")
        self.reader = PlateReader(m / "plate_ocr.onnx", threads)

    def vehicles(self, img, helmets=True) -> list[Vehicle]:
        vs = seat_riders(self.road(img))
        if helmets:
            rs = [r for v in vs for r in v.riders]
            for r, got in zip(rs, self.helmet(img, [r.box for r in rs])):
                if got:
                    r.no_helmet, r.head = got
        return vs

    def plate(self, img, v: Box):
        """Find and read the plate of one vehicle. Returns (PlateRead, plate picture) or None."""
        c = crop(img, v.xyxy(), 0.05)
        b = self.finder(c)
        if b is None:
            return None
        pic = crop(c, b[:4], 0.04)
        return self.reader.read(pic), pic
