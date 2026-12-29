"""Indian number plate reader.

A CTC text model (Awiros ANPR-OCR, Apache-2.0) gives a probability for every
character at every step. Instead of taking the best character each time, we look
for the most likely string that is also a legal Indian plate number, so that an
"O" in the digit part is read as "0" and frame text such as "IND" is dropped.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
import cv2
import numpy as np
import onnxruntime as ort

STATES = set("AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ "
             "NL OD OR PB PY RJ SK TN TR TS TG UK UA UP WB".split())
PLATE_RE = re.compile(r"^(?:([A-Z]{2})\d{1,2}[A-Z]{0,3}\d{4}|\d{2}BH\d{4}[A-HJ-NP-Z]{1,2})$")
CHARS = [""] + list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz") + [" "]


def is_valid_plate(text: str) -> bool:
    m = PLATE_RE.match(text)
    return bool(m) and (m.group(1) is None or m.group(1) in STATES)


def pretty(text: str) -> str:
    m = re.match(r"^([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{4})$", text)
    return " ".join(p for p in m.groups() if p) if m else text


@dataclass
class PlateRead:
    text: str
    confidence: float      # chance of the weakest character, 0 to 1
    valid: bool            # matches the Indian format and a real state code
    raw: str               # what the model said before the format rules


def _templates():
    out = []
    for d in (2, 1):
        for a in (2, 1, 3, 0):
            out.append("L" * 2 + "D" * d + "L" * a + "D" * 4)
    out += ["DDBHDDDDLL", "DDBHDDDDL"]
    return out


TEMPLATES = _templates()
DIG = np.arange(1, 11)          # model indexes of 0-9
LET = np.arange(11, 37)         # model indexes of A-Z
# Small cost for rare shapes, so that they are chosen only when the picture says so.
PRIOR = {"LLDDLLDDDD": 0.0, "LLDDLDDDD": 0.7, "LLDDLLLDDDD": 1.5, "LLDLLDDDD": 2.0, "LLDLDDDD": 2.0,
         "LLDLLLDDDD": 1.5, "LLDDDDDD": 3.0, "LLDDDDD": 4.0}


N = max(map(len, TEMPLATES))
K = len(TEMPLATES)
LEN = np.array([len(t) for t in TEMPLATES])
# MASK[k, i, c] is 0 where template k allows character c at place i, else a huge cost.
MASK = np.full((K, N, 36), -1e9)
for _k, _t in enumerate(TEMPLATES):
    for _i, _c in enumerate(_t):
        MASK[_k, _i, slice(0, 10) if _c == "D" else slice(10, 36) if _c == "L" else CHARS.index(_c) - 1] = 0.0
COST = np.array([PRIOR.get(t, 3.0) for t in TEMPLATES])


def _search(lp: np.ndarray, skip: float):
    """Best path through every template at once (Viterbi search over CTC output).

    V[k, i, c]: template k is writing character c at place i.
    B[k, i]:    template k has finished i characters and is between characters.
    """
    T = lp.shape[0]
    junk = np.maximum(lp[:, 1:].max(1) - skip, lp[:, 0])    # text outside the plate is allowed at a cost
    kk = np.arange(K)
    ends = np.zeros((K, N + 1), bool); ends[:, 0] = True; ends[kk, LEN] = True
    V = np.full((K, N, 36), -1e9)
    B = np.full((K, N + 1), -1e9); B[:, 0] = 0.0
    hist = []
    gk, gi = np.ogrid[:K, :N]
    for t in range(T):
        a1 = V.argmax(2); m1 = V[gk, gi, a1]
        W = V.copy(); W[gk, gi, a1] = -2e9
        a2 = W.argmax(2); m2 = W[gk, gi, a2]
        prev = np.full((K, N, 36), -1e9)
        prev[:, 1:] = m1[:, :-1, None]
        prev[gk, np.arange(1, N)[None], a1[:, :-1]] = m2[:, :-1]     # same letter twice needs a gap
        opt = np.stack([V, np.broadcast_to(B[:, :N, None], V.shape), prev])
        how = opt.argmax(0)
        nV = opt.max(0) + lp[t, 1:37] + MASK
        fromchar = np.zeros((K, N + 1), bool)
        fromchar[:, 1:] = m1 > B[:, 1:]
        nB = B.copy(); nB[:, 1:] = np.maximum(B[:, 1:], m1)
        nB += np.where(ends, junk[t], lp[t, 0])
        hist.append((how, a1, a2, fromchar))
        V, B = nV, nB
    out = []
    for k, n in enumerate(LEN):
        c = int(V[k, n - 1].argmax())
        if V[k, n - 1, c] > B[k, n]:
            score, i, blank = V[k, n - 1, c], n - 1, False
        else:
            score, i, blank = B[k, n], n, True
        text, prob = ["?"] * n, [0.0] * n
        for t in range(T - 1, -1, -1):
            how, a1, a2, fromchar = hist[t]
            if blank:
                if fromchar[k, i]:
                    i -= 1; c = int(a1[k, i]); blank = False
            else:
                text[i] = CHARS[c + 1]
                prob[i] = max(prob[i], float(np.exp(lp[t, c + 1])))
                h = how[k, i, c]
                if h == 1:
                    blank = True
                elif h == 2:
                    i -= 1
                    c = int(a1[k, i]) if a1[k, i] != c else int(a2[k, i])
        out.append((float(score) - COST[k], "".join(text), min(prob)))
    return out


def greedy(lp: np.ndarray):
    a, m = lp.argmax(1), lp.max(1)
    text, prob, last = "", [], 0
    for k, v in zip(a, m):
        if k and k != last and CHARS[k] != " ":
            text += CHARS[k].upper(); prob.append(float(np.exp(v)))
        last = k
    return text, prob


def decode(p: np.ndarray, skip: float = 1.0) -> PlateRead:
    lp = np.log(np.clip(p, 1e-9, 1))
    # The model has separate capital and small letters; plates only have capitals.
    lp[:, 11:37] = np.logaddexp(lp[:, 11:37], lp[:, 37:63])
    lp[:, 37:63] = -20.7
    raw, prob = greedy(lp)
    raw = re.sub(r"[^A-Z0-9]", "", raw)
    if is_valid_plate(raw):
        return PlateRead(raw, min(prob), True, raw)
    if len(raw) < 5:
        return PlateRead(raw, 0.0, False, raw)
    best = max(((sc - (0.0 if is_valid_plate(tx) else 4.0), tx, pr) for sc, tx, pr in _search(lp, skip)),
               key=lambda x: x[0])
    return PlateRead(best[1], best[2], is_valid_plate(best[1]), raw)


def straighten(img: np.ndarray, limit: float = 0.6) -> np.ndarray:
    """Undo the slope of a plate seen from the side.

    Tries many slopes and keeps the one that gathers the letters into the sharpest rows.
    """
    h, w = img.shape[:2]
    g = cv2.cvtColor(cv2.resize(img, (max(16, w * 64 // h), 64)), cv2.COLOR_BGR2GRAY)
    e = np.abs(cv2.Sobel(cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32), cv2.CV_32F, 1, 0))
    m = int(e.shape[1] * 0.06)
    e = e[:, m: e.shape[1] - m]                 # the plate's own side edges would mislead it
    W = e.shape[1]

    def lean(a, k, width, height, **kw):
        pad = int(abs(k) * width) + 1
        return cv2.warpAffine(a, np.float32([[1, 0, 0], [k, 1, pad if k < 0 else 0]]), (width, height + pad), **kw)

    def sharp(k):
        r = lean(e, k, W, 64).sum(1)
        return float(((r / (r.sum() + 1e-6)) ** 2).sum())
    k = max(np.linspace(-limit, limit, 41), key=sharp)
    return img if abs(k) < 0.03 else lean(img, k, w, h, borderMode=cv2.BORDER_REPLICATE)


def _rows(img):
    """How much text there is in every row (sideways edges, smoothed)."""
    h, w = img.shape[:2]
    m, n = int(w * 0.08), max(3, h // 24 | 1)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    r = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))[:, m: w - m].mean(1)
    return np.convolve(r, np.ones(n) / n, "same")


def _band(r, low, pad):
    """First and last row that hold text."""
    i = np.nonzero(r > low * np.percentile(r, 95))[0]
    if len(i) < 3:
        return 0, len(r)
    p = max(1, int((i[-1] + 1 - i[0]) * pad))
    return max(0, i[0] - p), min(len(r), i[-1] + 1 + p)


def side_by_side(img, r):
    """Cut a two-line plate at the emptiest row near the middle and put the lines next to each other."""
    H, W = img.shape[:2]
    x = int(H * 0.28)
    c = x + int(r[x: max(x + 1, int(H * 0.72))].argmin())
    q = max(1, H // 30)
    top, bottom = img[: c + q], img[max(0, c - q):]
    T = max(top.shape[0], bottom.shape[0])
    return np.hstack([cv2.resize(top, (W, T)), cv2.resize(bottom, (W, T))])


def combine(reads: list[PlateRead]) -> PlateRead:
    """Several looks at one plate vote. Looks that disagree lower the confidence."""
    good = [r for r in reads if r.valid]
    if not good:
        return max(reads, key=lambda r: r.confidence)
    votes: dict[str, float] = {}
    for r in good:
        votes[r.text] = votes.get(r.text, 0.0) + r.confidence
    top = max(votes, key=votes.get)
    best = max((r for r in good if r.text == top), key=lambda r: r.confidence)
    return PlateRead(top, best.confidence * votes[top] / (sum(votes.values()) + 1e-9), True, best.raw)


class PlateReader:
    def __init__(self, model_path: str, threads: int = 2):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        self.s = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name

    @staticmethod
    def _prep(img: np.ndarray, width: int | None = None) -> np.ndarray:
        h, w = img.shape[:2]
        nw = width or max(1, min(int(w * 48 / h), 320))
        out = np.zeros((48, 320, 3), np.uint8)
        out[:, :nw] = cv2.resize(img, (nw, 48))
        return ((out.astype(np.float32) / 255 - 0.5) / 0.5).transpose(2, 0, 1)

    def read(self, img: np.ndarray) -> PlateRead:
        """Read one plate crop (BGR)."""
        h, w = img.shape[:2]
        if h < 6 or w < 12:
            return PlateRead("", 0.0, False, "")
        looks = [self._prep(img)]
        if w / h < 2.4:                                   # two lines, or one line seen at an angle
            flat = straighten(img)
            r = _rows(flat)
            a, b = _band(r, 0.35, 0.10)
            looks.append(self._prep(flat[a:b]))
            a, b = _band(r, 0.20, 0.06)
            two = side_by_side(flat[a:b], r[a:b])
            looks += [self._prep(two, n) for n in (200, 240, 280)]
        out = self.s.run(None, {self.name: np.stack(looks)})[0]
        return combine([decode(p) for p in out])
