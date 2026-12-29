"""Follows vehicles from frame to frame and decides when a rule was broken."""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import cv2
import numpy as np
from .detect import Box, Vehicle, iou, VEHICLES

# Section numbers: Motor Vehicles Act 1988, as amended in 2019. The officer confirms the section.
RULES = {
    "no_helmet": ("Riding without a helmet", "129 / 194D"),
    "triple_riding": ("More than two people on a two-wheeler", "128 / 194C"),
    "red_light": ("Crossed the stop line on red", "119 / 177A, 184"),
    "wrong_way": ("Driving against the traffic direction", "184"),
}


@dataclass
class CameraSetup:
    """Points are fractions of the picture (0 to 1), so they survive a change of resolution."""
    name: str = "Camera"
    place: str = ""
    stop_line: list | None = None       # [[x, y], [x, y]]
    signal_box: list | None = None      # [[x, y], [x, y]] around the traffic light
    flow: list | None = None            # arrow [[from], [to]]: the legal direction
    rules: list = field(default_factory=lambda: list(RULES))


@dataclass
class Track:
    id: int
    box: Box
    t: float
    path: list = field(default_factory=list)            # (time, x, y) of the point where it touches the road
    seen: int = 0
    labels: Counter = field(default_factory=Counter)
    helmet_votes: list = field(default_factory=list)    # highest no-helmet chance per frame
    rider_counts: list = field(default_factory=list)
    reported: set = field(default_factory=set)
    vel: tuple = (0.0, 0.0)

    @property
    def label(self): return self.labels.most_common(1)[0][0]


def signal_colour(img, box) -> str:
    """'red', 'amber', 'green' or 'unknown' from the lit lamp inside the marked box."""
    H, W = img.shape[:2]
    (xa, ya), (xb, yb) = box
    x1, x2 = sorted((int(xa * W), int(xb * W)))
    y1, y2 = sorted((int(ya * H), int(yb * H)))
    c = img[y1:y2, x1:x2]
    if c.size == 0:
        return "unknown"
    h, s, v = cv2.split(cv2.cvtColor(c, cv2.COLOR_BGR2HSV))
    lit = (s > 110) & (v > 130)
    n = {"red": int((lit & ((h < 10) | (h > 168))).sum()),
         "amber": int((lit & (h >= 14) & (h < 34)).sum()),
         "green": int((lit & (h >= 40) & (h < 100)).sum())}
    best = max(n, key=n.get)
    rest = sum(n.values()) - n[best]
    return best if n[best] >= max(12, 0.004 * c.shape[0] * c.shape[1]) and n[best] > 1.5 * rest else "unknown"


def side(p, a, b) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def crosses(p, q, a, b) -> bool:
    return side(p, a, b) * side(q, a, b) < 0 and side(a, p, q) * side(b, p, q) < 0


class Watcher:
    """Feed it frames in order; it returns (rule, track, chance) when a rule is broken."""
    RED_FOR = 1.0            # the light must have been red this long, so nobody is caught by a change
    MIN_FRAMES = 4

    def __init__(self, cam: CameraSetup, size):
        self.cam, (self.W, self.H) = cam, size
        self.tracks: list[Track] = []
        self.next = 1
        self.red_since: float | None = None
        self.colour = "unknown"

    def _pt(self, p): return p[0] * self.W, p[1] * self.H

    def _match(self, vs: list[Vehicle], t: float):
        pairs = []
        for i, tr in enumerate(self.tracks):
            dt = t - tr.t
            b = tr.box
            dx, dy = tr.vel[0] * dt, tr.vel[1] * dt
            guess = Box(b.x1 + dx, b.y1 + dy, b.x2 + dx, b.y2 + dy, b.label, 1)
            for j, v in enumerate(vs):
                two = (v.box.label == "motorcycle") == (tr.label == "motorcycle")
                o = iou(guess, v.box)
                far = np.hypot(guess.foot[0] - v.box.foot[0], guess.foot[1] - v.box.foot[1]) / max(b.w, b.h)
                size = min(b.h, v.box.h) / max(b.h, v.box.h)
                if two and size > 0.55 and (o > 0.15 or far < 0.45):
                    pairs.append((o - 0.5 * far, i, j))
        a, b2 = {}, set()
        for _, i, j in sorted(pairs, reverse=True):
            if i not in a and j not in b2:
                a[i] = j; b2.add(j)
        return a, b2

    def step(self, img, vs: list[Vehicle], t: float):
        if self.cam.signal_box:
            c = signal_colour(img, self.cam.signal_box)
            if c != "unknown":                           # a dropped reading keeps the last colour
                self.colour = c
                if c == "red" and self.red_since is None:
                    self.red_since = t
                elif c != "red":
                    self.red_since = None
        matched, used = self._match(vs, t)
        out = []
        live = []
        for i, tr in enumerate(self.tracks):
            if i in matched:
                v = vs[matched[i]]
                old, dt = tr.box, max(t - tr.t, 1e-3)
                step = ((v.box.foot[0] - old.foot[0]) / dt, (v.box.foot[1] - old.foot[1]) / dt)
                tr.vel = (0.5 * tr.vel[0] + 0.5 * step[0], 0.5 * tr.vel[1] + 0.5 * step[1])
                self._update(tr, v, t)
                out += self._judge(tr, t)
                live.append((tr, v))
        self.tracks = [tr for i, tr in enumerate(self.tracks) if i in matched or t - tr.t < 1.0]
        for j, v in enumerate(vs):
            if j not in used:
                tr = Track(self.next, v.box, t); self.next += 1
                self._update(tr, v, t)
                self.tracks.append(tr); live.append((tr, v))
        return out, live

    def _update(self, tr: Track, v: Vehicle, t: float):
        tr.box, tr.t = v.box, t
        tr.seen += 1
        tr.labels[v.box.label] += 1
        tr.path.append((t, *v.box.foot))
        if v.box.label == "motorcycle":
            known = [r.no_helmet for r in v.riders if r.no_helmet is not None]
            if known:
                tr.helmet_votes.append(max(known))
            tr.rider_counts.append(len(v.riders))

    def _judge(self, tr: Track, t: float):
        out = []

        def hit(rule, chance):
            if rule in self.cam.rules and rule not in tr.reported:
                tr.reported.add(rule); out.append((rule, tr, float(chance)))

        if tr.seen < self.MIN_FRAMES:
            return out
        if len(tr.helmet_votes) >= self.MIN_FRAMES:
            m = float(np.median(tr.helmet_votes))
            if m >= 0.8:
                hit("no_helmet", m)
        three = [n >= 3 for n in tr.rider_counts]
        if sum(three) >= self.MIN_FRAMES and np.mean(three) >= 0.6:
            hit("triple_riding", np.mean(three))
        (_, *p), (_, *q) = tr.path[-2], tr.path[-1]
        if self.cam.stop_line and self.red_since is not None and t - self.red_since >= self.RED_FOR:
            a, b = map(self._pt, self.cam.stop_line)
            if crosses(p, q, a, b) and self._forward(p, q):
                hit("red_light", 0.9)
        if self.cam.flow:
            (fx, fy), (gx, gy) = map(self._pt, self.cam.flow)
            f = np.array([gx - fx, gy - fy]); f = f / (np.linalg.norm(f) + 1e-9)
            first = np.array(tr.path[0][1:]); move = np.array(q) - first
            far = np.linalg.norm(move)
            if t - tr.path[0][0] >= 1.0 and far > 1.2 * max(tr.box.w, tr.box.h) and move @ f / far < -0.8:
                hit("wrong_way", 0.8)
        return out

    def _forward(self, p, q):
        """With a flow arrow, only crossing the line along the arrow counts as jumping the signal."""
        if not self.cam.flow:
            return True
        a, b = map(self._pt, self.cam.flow)
        return (q[0] - p[0]) * (b[0] - a[0]) + (q[1] - p[1]) * (b[1] - a[1]) > 0


def vote_plate(reads):
    """Combine plate readings of one vehicle from several frames.

    Every reading votes with its confidence. Returns (text, confidence, frames that agree).
    """
    score, best, n = defaultdict(float), defaultdict(float), Counter()
    for r in reads:
        if r.valid:
            score[r.text] += r.confidence; best[r.text] = max(best[r.text], r.confidence); n[r.text] += 1
    if not score:
        return "", 0.0, 0
    top = max(score, key=score.get)
    share = score[top] / sum(score.values())
    return top, best[top] * share, n[top]
