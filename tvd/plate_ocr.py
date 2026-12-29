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


def odisha_or_daman(p: np.ndarray, district: str) -> np.ndarray:
    """The model often takes the O of OD (Odisha) for a D, which gives DD (Dadra, Daman and Diu).

    DD only has the districts 01 to 03, so DD05 has to be OD05. Odisha has about 25 times as many
    registered vehicles (5.2 million against 0.2 million in 2015), so DD needs much better evidence.
    """
    O, D = [CHARS.index(c) for c in "Oo"], [CHARS.index(c) for c in "Dd"]
    p = p.copy()
    t = int(np.nonzero(p[:, D].sum(1) > 0.3)[0][0]) if (p[:, D].sum(1) > 0.3).any() else 0
    while t < len(p) and p[t, D].sum() > 0.05:            # the steps that write the first letter
        o, d = p[t, O].sum(), p[t, D].sum()
        share = 25 * o / (25 * o + d) if district in ("01", "02", "03") else 1.0
        p[t, O + D] = 0
        p[t, O[0]], p[t, D[0]] = (o + d) * share, (o + d) * (1 - share)
        t += 1
    return p


def decode(p: np.ndarray, skip: float = 1.0) -> PlateRead:
    r = _decode(p, skip)
    if r.text.startswith("DD") and r.valid:
        district = re.match(r"DD(\d{1,2})[A-Z]{0,3}\d{4}$", r.text).group(1)      # older plates may have one digit
        r = _decode(odisha_or_daman(p, district.zfill(2)), skip)
        if r.text.startswith("DD"):                       # in the tests every such reading was really OD
            r.confidence = min(r.confidence, 0.5)
    return r


def _decode(p: np.ndarray, skip: float) -> PlateRead:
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


HEIGHT = 96        # every plate is scaled to this height before its lines are looked for


def _letter_edges(img: np.ndarray) -> np.ndarray:
    """Strong where the picture changes from left to right, as it does at every letter."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    e = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))
    return np.minimum(e, np.percentile(e, 97))


def level(img: np.ndarray, limit: float = 0.6):
    """Undo the slope of a plate seen from the side.

    Tries many slopes and keeps the one that gathers the letters into the sharpest rows.
    Returns the levelled picture, its letter edges, and how much text each row holds.
    """
    h, w = img.shape[:2]
    W = max(24, w * HEIGHT // h)
    img = cv2.resize(img, (W, HEIGHT), interpolation=cv2.INTER_AREA if h > HEIGHT else cv2.INTER_LINEAR)
    edges = _letter_edges(img)
    m = int(W * 0.08)
    inside = np.zeros_like(edges)                         # the plate's own frame would mislead it
    inside[4:-4, m: W - m] = 1
    edges *= inside

    def lean(a, k, **kw):
        pad = int(abs(k) * W) + 1
        return cv2.warpAffine(a, np.float32([[1, 0, 0], [k, 1, pad if k < 0 else 0]]), (W, HEIGHT + pad), **kw)

    def sharp(k):
        r = lean(edges, k).sum(1)
        return float(((r / (r.sum() + 1e-6)) ** 2).sum())
    k = max(np.linspace(-limit, limit, 49), key=sharp)
    edges, seen = lean(edges, k), lean(inside, k).sum(1)
    # Average over the real picture only, not over the corners that levelling adds.
    rows = np.where(seen > 0.3 * (W - 2 * m), edges.sum(1) / np.maximum(seen, 1), 0)
    return lean(img, k, borderMode=cv2.BORDER_REPLICATE), edges, np.convolve(rows, np.ones(5) / 5, "same")


def text_rows(rows: np.ndarray):
    """First row, emptiest row near the middle, and end of the text. The last value says how full that
    middle row is: under about 0.6 for two lines, over 0.9 for one line."""
    if rows.max() <= 0:
        return 0, len(rows) // 2, len(rows), 1.0
    i = np.nonzero(rows > 0.35 * np.percentile(rows[rows > 0], 90))[0]
    a, b = int(i[0]), int(i[-1]) + 1
    if b - a < 8:
        return 0, len(rows) // 2, len(rows), 1.0
    x = a + (b - a) // 4
    c = x + int(rows[x: a + (b - a) * 3 // 4].argmin())
    return a, c, b, float(rows[c] / (np.percentile(rows[a:b], 75) + 1e-6))


def side_by_side(top: np.ndarray, bottom: np.ndarray, same_width: bool) -> np.ndarray:
    """Put the two lines of a plate next to each other, the way the reading model expects them."""
    if same_width:
        T, W = max(len(top), len(bottom)), max(top.shape[1], bottom.shape[1])
        return np.hstack([cv2.resize(top, (W, T)), cv2.resize(bottom, (W, T))])
    return np.hstack([cv2.resize(x, (max(6, x.shape[1] * 48 // len(x)), 48)) for x in (top, bottom)])


def _trim(line: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Cut off the empty space left and right of the letters. The model fills such gaps with invented letters."""
    col = np.convolve(edges.mean(0), np.ones(7) / 7, "same")
    i = np.nonzero(col > 0.35 * np.percentile(col, 85))[0]
    if len(i) < 3:
        return line
    m = max(2, len(edges) // 5)
    return line[:, max(0, i[0] - m): i[-1] + 1 + m]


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
            looks += self._more_looks(img)
        out = self.s.run(None, {self.name: np.stack(looks)})[0]
        return combine([decode(p) for p in out])

    def _more_looks(self, img):
        flat, edges, rows = level(img)
        a, c, b, middle = text_rows(rows)
        p, q = int((b - a) * 0.06) + 1, max(1, int((b - a) * 0.03))
        band = flat[max(0, a - p): b + p]
        natural = band.shape[1] / len(band) * 48
        looks = [self._prep(band)]
        fit = lambda n: int(np.clip(n, 60, 320))
        if middle > 0.7:                                  # one line
            return looks + [self._prep(band, fit(natural * k)) for k in (0.8, 1.25)]
        top, bottom = flat[max(0, a - p): c + q], flat[max(0, c - q): b + p]
        full = side_by_side(top, bottom, same_width=True)
        tight = side_by_side(_trim(top, edges[a:c]), _trim(bottom, edges[c:b]), same_width=False)
        looks += [self._prep(full, n) for n in (200, 240, 280)]
        looks += [self._prep(tight, n) for n in (180, 220, 260)]
        return looks + [self._prep(tight, fit(tight.shape[1] * k)) for k in (0.6, 0.7, 0.8)]
