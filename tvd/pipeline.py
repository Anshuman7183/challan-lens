"""Turns a picture or a video into alerts."""
from __future__ import annotations
import threading
import time
import cv2
import numpy as np
from .detect import Analyser, Box, head_box, crop
from .plate_ocr import pretty
from .rules import CameraSetup, Watcher, vote_plate, RULES

READABLE = 0.5       # below this the plate box stays empty and the officer types the number


def _jpg(img, q=90):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def _mark(img, box: Box, riders, rule, line):
    out = img.copy()
    k = max(2, img.shape[1] // 600)
    red = (40, 40, 230)
    cv2.rectangle(out, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), red, k)
    if rule in ("no_helmet", "triple_riding"):
        for r in riders:
            h = [int(v) for v in r.head or head_box(r.box)]
            bad = rule == "triple_riding" or (r.no_helmet or 0) >= 0.6
            cv2.rectangle(out, h[:2], h[2:], red if bad else (80, 200, 80), k)
    if line:
        H, W = img.shape[:2]
        p, q = [(int(x * W), int(y * H)) for x, y in line]
        cv2.line(out, p, q, (0, 215, 255), k)
    return out


def _around(img, box, riders):
    x1 = min([box.x1] + [r.box.x1 for r in riders]); y1 = min([box.y1] + [r.box.y1 for r in riders])
    x2 = max([box.x2] + [r.box.x2 for r in riders]); y2 = max([box.y2] + [r.box.y2 for r in riders])
    return crop(img, (x1, y1, x2, y2), 0.12)


def _pictures(img, veh, rule, line, plate_pic):
    pics = {"scene": _jpg(_mark(img, veh.box, veh.riders, rule, line), 85),
            "vehicle": _jpg(_around(img, veh.box, veh.riders))}
    if plate_pic is not None and plate_pic.size:
        s = max(1, 240 // plate_pic.shape[1])
        pics["plate"] = _jpg(cv2.resize(plate_pic, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), 95)
    return pics


def recorded(cap, src, every, stop):
    """Frames of a video file, a few per second, with their time in the video."""
    n = -1
    while not stop() and cap.grab():
        n += 1
        if n % every == 0:
            ok, img = cap.retrieve()
            if not ok:
                return
            yield n / src, img


def newest(source, cap, fps, stop, wait=5.0):
    """Frames of a live camera. Always the newest one, so a slow computer skips frames instead of falling behind."""
    box, done, start = {"n": 0}, threading.Event(), time.time()

    def read():
        c = cap
        while not done.is_set():
            ok, img = c.read()
            if ok:
                box["now"] = (time.time() - start, img); box["n"] += 1
            else:                                          # the camera dropped out: keep trying
                c.release()
                if done.wait(wait):
                    break
                c = cv2.VideoCapture(source)
        c.release()
    threading.Thread(target=read, daemon=True).start()
    last = 0
    try:
        while not stop():
            t = time.time()
            if box["n"] != last:
                last = box["n"]
                yield box["now"]
            time.sleep(max(0.01, 1 / fps - (time.time() - t)))
    finally:
        done.set()


class Pipeline:
    def __init__(self, analyser: Analyser, store, on_alert=lambda a: None, repeat_minutes=10):
        self.a, self.store, self.on_alert, self.repeat = analyser, store, on_alert, repeat_minutes * 60

    def _raise(self, cam, rule, chance, veh_label, pics, plate, conf, frames, vt):
        if conf < READABLE:
            plate = ""
        if plate and self.store.recent_same(cam.name, rule, plate, time.time() - self.repeat):
            return None
        i = self.store.add(pics, camera=cam.name, place=cam.place, rule=rule, vehicle=veh_label, chance=chance,
                           plate=plate, plate_conf=conf, plate_frames=frames, video_time=vt)
        a = self.store.get(i)
        self.on_alert(a)
        return a

    def photo(self, img, cam: CameraSetup):
        """One picture: only helmet and rider count can be judged."""
        out = []
        for v in self.a.vehicles(img):
            if v.box.label != "motorcycle":
                continue
            hits = []
            worst = max([r.no_helmet or 0 for r in v.riders], default=0)
            if "no_helmet" in cam.rules and worst >= 0.85:
                hits.append(("no_helmet", worst))
            if "triple_riding" in cam.rules and len(v.riders) >= 3:
                hits.append(("triple_riding", min(r.box.score for r in v.riders)))
            if not hits:
                continue
            got = self.a.plate(img, v.box)
            read, pic = got if got else (None, None)
            for rule, ch in hits:
                a = self._raise(cam, rule, ch, v.box.label, _pictures(img, v, rule, None, pic),
                                read.text if read and read.valid else "", read.confidence if read and read.valid else 0.0, 1, None)
                if a:
                    out.append(a)
        return out

    def video(self, source, cam: CameraSetup, fps=6.0, progress=lambda f: None, stop=lambda: False, live=False, draw=None):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError("The video could not be opened.")
        src = cap.get(cv2.CAP_PROP_FPS) or 25
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        every = max(1, round(src / fps))
        w = Watcher(cam, (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        helmets = "no_helmet" in cam.rules
        reads, best = {}, {}        # per vehicle: plate readings, and the sharpest plate picture
        pending = []                # broken rules waiting a moment for better plate pictures
        out = []

        def finish(p):
            tr, rule, chance, frame, veh, t = p
            text, conf, frames = vote_plate(reads.get(tr.id, []))
            pic = best.get(tr.id, (0, None))[1]
            pics = _pictures(frame, veh, rule, cam.stop_line if rule == "red_light" else None, pic)
            a = self._raise(cam, rule, chance, tr.label, pics, text, conf, frames, None if live else t)
            if a:
                out.append(a)

        frames = newest(source, cap, fps, stop) if live else recorded(cap, src, every, stop)
        for t, img in frames:
            hits, now = w.step(img, self.a.vehicles(img, helmets), t)
            by_id = {tr.id: v for tr, v in now}
            for rule, tr, ch in hits:
                pending.append((tr, rule, ch, img.copy(), by_id[tr.id], t))
            # Plates are read when the vehicle is big enough, a few times each, from the clearest frames.
            hot = {p[0].id for p in pending}
            for tr, v in now:
                r = reads.setdefault(tr.id, [])
                size = v.box.w * v.box.h
                if len(r) < (12 if tr.id in hot else 8) and v.box.w > 40 and size > 0.8 * best.get(tr.id, (0, None))[0]:
                    got = self.a.plate(img, v.box)
                    if got:
                        r.append(got[0])
                        if size >= best.get(tr.id, (0, None))[0]:
                            best[tr.id] = (size, got[1])
            alive = {tr.id for tr in w.tracks}
            ready = [t - p[5] > 1.0 or p[0].id not in alive for p in pending]
            for p, r in zip(pending, ready):
                if r:
                    finish(p)
            pending = [p for p, r in zip(pending, ready) if not r]
            for k in [k for k in reads if k not in alive and k not in {p[0].id for p in pending}]:
                reads.pop(k); best.pop(k, None)
            if draw:
                draw(img, w, now, t)
            if total and not live:
                progress(min(1.0, t * src / total))
        for p in pending:
            finish(p)
        if not live:
            cap.release()
        return out
