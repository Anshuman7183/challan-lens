"""Train and test the helmet check that finds the head first.

    python training-scripts/cache_det.py "helmet-data/images/*.png" found.pkl
    python training-scripts/road_pictures.py road-pictures
    python training-scripts/helmet_parts.py found.pkl road-pictures models/helmet.npz

Two sources: the Bike Helmet Detection pictures, with drawn head boxes, and riders from Indian roads that were
labelled by eye (road_heads.csv: helmet yes, no or unclear). The test is strict: heads from one helmet picture are never
in training and test at the same time, and each road is judged by a classifier that never saw that road.
"""
import argparse, csv, pickle, sys, time, warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from road_pictures import saved_as
from tvd.detect import Box, HelmetCheck, crop, head_box, session

ROADS = ["jodhpur", "jodhpur-rain", "chennai"]
MIRRORED = [False, True, False, True]                       # the four copies of each head, see copies()
N = HelmetCheck.PARTS
Y, X = (np.mgrid[:N, :N].reshape(2, -1) + 0.5) / N          # the middle of each part


def labelled_heads(found):
    """Pairs every labelled head with a person found by cache_det.py: (picture, person box, helmet or not, head box)."""
    out = []
    for f, _, boxes, kinds, _ in pickle.load(open(found, "rb")):
        people, used = [b for b, k in zip(boxes, kinds) if k == 0], set()
        for ob in ET.parse(f.replace("/images/", "/annotations/").rsplit(".", 1)[0] + ".xml").getroot().iter("object"):
            q = [float(ob.find("bndbox/" + k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
            cx, cy, best = (q[0] + q[2]) / 2, (q[1] + q[3]) / 2, None
            for i, b in enumerate(people):
                w, h = b[2] - b[0], b[3] - b[1]
                if i not in used and b[0] <= cx <= b[2] and b[1] - .05 * h <= cy <= b[1] + .35 * h:
                    d = abs(b[1] - q[1]) / h + abs((b[0] + b[2]) / 2 - cx) / w
                    if best is None or d < best[0]:
                        best = d, i
            if best:
                used.add(best[1])
                out.append((f, people[best[1]], ob.find("name").text == "With Helmet", q))
    return out


def road_heads(folder):
    """(picture, person box, helmet: True, False or None for unclear, place)"""
    with open(Path(__file__).with_name("road_heads.csv"), newline="") as f:
        return [(str(saved_as(folder, r["place"], r["picture"])), [float(r[k]) for k in ("x1", "y1", "x2", "y2")],
                 {"yes": True, "no": False}.get(r["helmet"]), r["place"]) for r in csv.DictReader(f)]


def copies(c, seed):
    """The head as it is, mirrored, small and blurred, and small, dark and mirrored."""
    r = np.random.RandomState(seed)

    def small(c, n):
        c = cv2.GaussianBlur(cv2.resize(c, (n, n), interpolation=cv2.INTER_AREA), (3, 3), r.uniform(.3, .9))
        return cv2.imdecode(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, int(r.randint(50, 90))])[1], 1)
    flip = c[:, ::-1].copy()
    dark = (255 * (flip / 255.) ** r.uniform(1, 1.8) * r.uniform(.35, .8)).astype(np.uint8)
    return [c, flip, small(c, 48), small(dark, 36)]


def fit(x, y, C, weight=None):
    """A linear classifier, as plain weights for the original numbers."""
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    m.fit(x, y, logisticregression__sample_weight=weight)
    w = m[1].coef_[0] / m[0].scale_
    return w, m[1].intercept_[0] - w @ m[0].mean_


def on_head(q, mirrored):
    x = 1 - X if mirrored else X
    return (x >= q[0]) & (x <= q[2]) & (Y >= q[1]) & (Y <= q[3])


def head_finder(parts, where):
    """Which parts show the head? Learned from the drawn boxes."""
    y = np.array([[on_head(q, m) for m in MIRRORED] for q in where]).ravel()
    pick = np.random.RandomState(0).choice(len(y), min(40000, len(y)), replace=False)
    return fit(parts.reshape(-1, 384)[pick], y[pick], .01)


def seen(parts, finder):
    """The 384 numbers the helmet decision is made from: the parts, weighted by how much they look like a head."""
    share = np.exp(np.minimum(parts @ finder[0] + finder[1], 8))
    return np.einsum("...p,...pd->...d", share / share.sum(-1, keepdims=True), parts)


def helmet_fit(x, y, road):
    return fit(x.reshape(-1, 384), np.repeat(y, 4), .003, np.repeat(np.where(road, 2., 1.), 4))   # a road head counts twice


def report(name, y, p):
    cells = [f"{t}: right {y[p >= t].mean():.1%}, finds {(p >= t)[y == 1].mean():.1%}, wrong {int((p >= t)[y == 0].sum())}" for t in (.8, .85, .9)]
    print(f"{name:26} {int((y == 0).sum()):4} helmets {int(y.sum()):4} bare | auc {roc_auc_score(y, p):.3f} | " + " | ".join(cells), flush=True)


def main(a):
    drawn, road = labelled_heads(a.found), road_heads(a.pictures)
    heads = [(f, b, ok) for f, b, ok, _ in drawn + road]
    bare = np.array([-1 if ok is None else int(not ok) for *_, ok in heads])
    place = np.array(["helmet pictures"] * len(drawn) + [r[3] for r in road])
    print("heads:", {p: int((place == p).sum()) for p in dict.fromkeys(place)}, "| unclear:", int((bare < 0).sum()), flush=True)
    check = HelmetCheck.__new__(HelmetCheck)
    check.s = session(a.model, 1)
    check.name = check.s.get_inputs()[0].name

    def one(i):
        f, b, _ = heads[i]
        hb = head_box(Box(*b, "person", 1))
        c = crop(cv2.imread(f), hb)
        x0, y0 = int(max(0, hb[0])), int(max(0, hb[1]))
        q = drawn[i][3] if i < len(drawn) else (x0, y0, x0, y0)
        return check.parts(copies(c, i)).astype(np.float16), [(q[0] - x0) / c.shape[1], (q[1] - y0) / c.shape[0], (q[2] - x0) / c.shape[1], (q[3] - y0) / c.shape[0]]
    t = time.time()
    if a.features and Path(a.features).exists():
        z = np.load(a.features)
        parts, where = z["parts"], z["where"]
    else:
        with ThreadPoolExecutor(4) as pool:
            parts, where = map(np.array, zip(*pool.map(one, range(len(heads)))))
        if a.features:
            np.savez(a.features, parts=parts, where=where)
    print(f"features: {time.time() - t:.0f} s", flush=True)
    parts, n = parts.astype(np.float32), len(drawn)
    clear, is_road = np.where(bare >= 0)[0], place != "helmet pictures"
    say = lambda x, m: 1 / (1 + np.exp(-(x @ m[0] + m[1])))

    # Test 1: the helmet pictures, in five groups of pictures
    p = np.zeros((n, 4))
    for tr, te in GroupKFold(5).split(np.arange(n), groups=[f for f, *_ in drawn]):
        finder = head_finder(parts[tr], where[tr])
        x, use = seen(parts, finder), np.concatenate([tr, clear[clear >= n]])
        p[te] = say(x[te], helmet_fit(x[use], bare[use], is_road[use]))
    for v, name in ((0, "helmet pictures"), (2, "the same, 48 pixels wide")):
        report(name, bare[:n], p[:, v])

    # Test 2: each road, judged by a classifier that never saw it
    finder = head_finder(parts[:n], where[:n])
    x, every = seen(parts, finder), np.zeros(len(heads))
    for r in ROADS:
        use, te = clear[place[clear] != r], clear[place[clear] == r]
        m = helmet_fit(x[use], bare[use], is_road[use])
        every[place == r] = say(x[place == r, 0], m)
        report(r, bare[te], every[te])
    te = clear[clear >= n]
    report("all roads", bare[te], every[te])
    print("unclear road heads flagged at 0.85:", int((every[(bare < 0)] >= .85).sum()), "of", int((bare < 0).sum()))

    # The released classifier learns from everything
    w, b = helmet_fit(x[clear], bare[clear], is_road[clear])
    np.savez(a.out, w=np.float32(w), b=np.float32(b), head_w=np.float32(finder[0]), head_b=np.float32(finder[1]))
    print("written:", a.out)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    A.add_argument("found", help="pickle file from cache_det.py")
    A.add_argument("pictures", help="folder from road_pictures.py")
    A.add_argument("out", help="classifier to write, for example models/helmet.npz")
    A.add_argument("--model", default=ROOT / "models" / "features.onnx")
    A.add_argument("--features", help="npz file to keep the picture features in, so that a second run is quick")
    main(A.parse_args())
