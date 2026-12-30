import io, os, sys
from pathlib import Path
import cv2, numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tvd.detect import Analyser, Box, HelmetCheck, Rider, Vehicle, seat_riders
from tvd.pipeline import _mark
from tvd.plate_ocr import CHARS, PlateRead, decode, is_valid_plate, pretty
from tvd.rules import CameraSetup, Watcher, signal_colour, vote_plate
from tvd.store import Store


def model_output(text, junk="", sure=0.98):
    """What the text model would give for this text: each letter for two steps, then a gap."""
    steps = []
    for c in text + junk:
        steps += [CHARS.index(c)] * 2 + [0]
    steps += [0] * max(0, 40 - len(steps))
    p = np.full((len(steps), len(CHARS)), (1 - sure) / (len(CHARS) - 1))
    p[np.arange(len(steps)), steps] = sure
    return p


@pytest.mark.parametrize("t,ok", [("MH12AB1234", 1), ("DL1CS1234", 1), ("22BH1234AA", 1), ("KA011234", 1), ("XX12AB1234", 0),
                                  ("MH12AB123", 0), ("27A11517", 0), ("", 0), ("22BH1234IO", 0)])
def test_format(t, ok): assert is_valid_plate(t) == bool(ok)

def test_pretty(): assert pretty("MH12AB1234") == "MH 12 AB 1234"

@pytest.mark.parametrize("t", ["MH12AB1234", "MH11AA1111", "DL1CS1234", "HR55AB1234", "22BH1234AA"])
def test_reads_clean_plate(t):
    r = decode(model_output(t)); assert (r.text, r.valid) == (t, True) and r.confidence > 0.9

def test_extra_text_after_plate_is_dropped(): assert decode(model_output("MH04AB1234", "MH")).text == "MH04AB1234"
def test_letter_o_in_number_part_becomes_zero():
    p = model_output("MH12ABO234"); i = 18
    p[i:i + 2, CHARS.index("O")] = 0.6; p[i:i + 2, CHARS.index("0")] = 0.38
    assert decode(p).text == "MH12AB0234"
def test_empty_picture_gives_nothing():
    r = decode(model_output("")); assert not r.valid and r.confidence == 0

def test_vote_prefers_agreement():
    R = lambda t, c, v=True: PlateRead(t, c, v, t)
    t, c, n = vote_plate([R("MH12AB1234", .9), R("MH12AB1234", .8), R("MH12AB1284", .7), R("27A115", .9, False)])
    assert (t, n) == ("MH12AB1234", 2) and c < 0.9
    assert vote_plate([]) == ("", 0.0, 0)

def test_riders_are_put_on_the_right_bike():
    bike, p1, p2 = Box(100, 200, 200, 320, "motorcycle", .9), Box(110, 120, 170, 290, "person", .9), Box(150, 125, 205, 295, "person", .8)
    walker, same = Box(400, 100, 440, 300, "person", .9), Box(112, 122, 172, 291, "person", .5)
    v, = seat_riders([bike, p1, p2, walker, same]); assert len(v.riders) == 2


def bike(x, y, riders=1, bad=0.0):
    b = Box(x - 30, y - 80, x + 30, y, "motorcycle", .9)
    return Vehicle(b, [Rider(Box(x - 25, y - 160, x + 25, y - 20, "person", .9), bad) for _ in range(riders)])

def scene(colour):
    img = np.full((600, 800, 3), 90, np.uint8)
    cv2.circle(img, (770, 40), 14, {"red": (40, 40, 250), "green": (120, 230, 40), "amber": (0, 190, 255)}[colour], -1)
    return img

CAM = dict(stop_line=[[0, .7], [1, .7]], signal_box=[[.93, .0], [1, .14]], flow=[[.5, .95], [.5, .1]])

def run(colours, ys, riders=1, bad=0.0, cam=None, x=400):
    w, out = Watcher(CameraSetup(**(CAM if cam is None else cam)), (800, 600)), []
    for i, (c, y) in enumerate(zip(colours, ys)):
        out += [r for r, *_ in w.step(scene(c), [bike(x, y, riders, bad)], i / 6)[0]]
    return out

@pytest.mark.parametrize("c", ["red", "green", "amber"])
def test_signal_colour(c): assert signal_colour(scene(c), CAM["signal_box"]) == c

UP = list(range(590, 290, -15))
def test_crossing_on_red_is_reported_once(): assert run(["red"] * 20, UP) == ["red_light"]
def test_crossing_on_green_is_fine(): assert run(["green"] * 20, UP) == []
def test_crossing_on_amber_is_fine(): assert run(["amber"] * 20, UP) == []
def test_waiting_behind_the_line_is_fine(): assert run(["red"] * 20, [560] * 20) == []
def test_light_that_just_turned_red_is_not_used(): assert run(["green"] * 9 + ["red"] * 11, UP) == []
def test_other_direction_is_wrong_way_not_red_light(): assert run(["red"] * 20, UP[::-1]) == ["wrong_way"]
def test_no_helmet_needs_several_frames():
    assert run(["green"] * 3, [500] * 3, bad=.95) == []
    assert run(["green"] * 8, [500] * 8, bad=.95) == ["no_helmet"]
    assert run(["green"] * 8, [500] * 8, bad=.6) == []
def helmet_check():
    """A helmet check with easy numbers: number 0 of a part says "this is a head", number 1 says "no helmet"."""
    h = HelmetCheck.__new__(HelmetCheck)
    h.head_w, h.head_b, h.w, h.b = np.zeros(384), 0.0, np.zeros(384), 0.0
    h.head_w[0] = h.w[1] = 1
    return h

@pytest.mark.parametrize("row,col", [(1, 4), (0, 0), (3, 6)])
def test_only_the_parts_that_show_the_head_count(row, col):
    parts = np.zeros((9, 9, 384), np.float32)
    parts[..., 0], parts[..., 1] = -10, -6                  # everything around the head looks like "helmet"
    parts[row:row + 2, col:col + 2, 0], parts[row:row + 2, col:col + 2, 1] = 6, 6
    chance, x, y, size = helmet_check().look(parts.reshape(81, 384))
    assert chance > 0.99 and (x, y) == pytest.approx(((col + 1) / 9, (row + 1) / 9), abs=0.01) and 0.25 <= size < 0.35

def test_the_red_box_is_drawn_where_the_head_was_seen():
    grey, a = np.full((300, 300, 3), 128, np.uint8), Analyser.__new__(Analyser)
    a.road = lambda img: [Box(50, 50, 200, 280, "motorcycle", .9), Box(100, 40, 160, 200, "person", .9)]
    usual, seen = (120, 36), (150, 60)                      # on the edge of the usual head box, and of the one that was seen
    for head, red, clean in ((None, usual, seen), ((150.0, 40.0, 190.0, 80.0), seen, usual)):
        a.helmet = lambda img, boxes: [(.95, head)]
        v, = a.vehicles(grey)
        out = _mark(grey, v.box, v.riders, "no_helmet", None).astype(int)
        is_red = lambda x, y: (out[y - 4:y + 5, x - 6:x + 7, 2] - out[y - 4:y + 5, x - 6:x + 7, 0] > 100).any()
        assert is_red(*red) and not is_red(*clean)

def test_triple_riding():
    assert run(["green"] * 8, [500] * 8, riders=3) == ["triple_riding"]
    assert run(["green"] * 8, [500] * 8, riders=2) == []
def test_switched_off_rule_stays_quiet(): assert run(["red"] * 20, UP, cam={**CAM, "rules": ["no_helmet"]}) == []


def make(s, **k):
    a = dict(camera="C", place="P", rule="no_helmet", vehicle="motorcycle", chance=.9, plate="MH12AB1234", plate_conf=.95, plate_frames=3, video_time=1.0)
    return s.add({"scene": b"a", "vehicle": b"b"}, **{**a, **k})

def test_history_shows_tampering(tmp_path):
    s = Store(tmp_path); i = make(s); s.decide(i, "confirmed", "ravi", "MH12AB1234")
    assert s.history_ok() and s.evidence_ok(i)
    with s.db: s.db.execute("UPDATE history SET who='asha' WHERE who='ravi'")
    assert not s.history_ok()
    (tmp_path / "evidence" / f"{i}-scene.jpg").write_bytes(b"x"); assert not s.evidence_ok(i)

def test_old_unconfirmed_alerts_are_deleted(tmp_path):
    s = Store(tmp_path); old, kept, new = make(s, created=1.0), make(s, created=1.0), make(s)
    s.decide(kept, "confirmed", "ravi", "MH12AB1234"); assert s.purge(30) == 1
    assert s.get(old) is None and s.get(kept) and s.get(new) and not (tmp_path / "evidence" / f"{old}-scene.jpg").exists()


@pytest.fixture
def web(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import tvd.server as v
    monkeypatch.setattr(v, "DATA", tmp_path); monkeypatch.delenv("TVD_USERS", raising=False)
    with TestClient(v.app) as c:
        c.headers["X-Review"] = "1"; yield c, v

def test_confirm_needs_a_full_plate(web):
    c, v = web; i = make(v.store, plate="")
    assert c.post(f"/api/alerts/{i}", json={"status": "confirmed", "plate": "MH12"}).status_code == 400
    assert c.post(f"/api/alerts/{i}", json={"status": "rejected"}).status_code == 400
    r = c.post(f"/api/alerts/{i}", json={"status": "confirmed", "plate": "mh 12 ab 1234"}); assert r.json()["plate"] == "MH12AB1234"
    assert "MH12AB1234" in c.get("/api/export.csv").text and c.get("/api/health").json()["history_intact"]

def test_changed_evidence_cannot_be_confirmed(web, tmp_path):
    c, v = web; i = make(v.store); (tmp_path / "evidence" / f"{i}-scene.jpg").write_bytes(b"x")
    assert c.post(f"/api/alerts/{i}", json={"status": "confirmed", "plate": "MH12AB1234"}).status_code == 409

def test_sign_in_and_foreign_pages(web, monkeypatch):
    c, v = web; i = make(v.store); body = {"status": "rejected", "reason": "No violation"}
    assert c.post(f"/api/alerts/{i}", json=body, headers={"X-Review": ""}).status_code == 403
    monkeypatch.setenv("TVD_USERS", "ravi:s3cret")
    assert c.get("/api/state").status_code == 401 and c.get("/api/state", auth=("ravi", "no")).status_code == 401
    assert c.post(f"/api/alerts/{i}", json=body, auth=("ravi", "s3cret")).json()["officer"] == "ravi"

def test_only_pictures_and_videos(web):
    c, _ = web; assert c.post("/api/check", files={"file": ("a.exe", b"x")}).status_code == 400
    assert c.post("/api/live", json={"url": "file:///etc/passwd", "camera": 1}).status_code == 400

def test_many_readers_at_once_get_the_right_rows(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    s = Store(tmp_path); ids = [make(s, plate=f"MH12AB{n:04d}") for n in range(8)]
    with ThreadPoolExecutor(8) as p:
        got = list(p.map(lambda n: s.get(ids[n % 8])["plate"], range(4000)))
    assert got == [f"MH12AB{n % 8:04d}" for n in range(4000)]


class FakeCamera:
    """A camera that gives 100 frames a second, then drops out once."""
    def __init__(self, frames): self.left = frames
    def read(self):
        import time; time.sleep(0.01); self.left -= 1
        return (self.left >= 0), np.zeros((4, 4, 3), np.uint8)
    def release(self): pass

def test_live_camera_skips_frames_and_reconnects(monkeypatch):
    import time, tvd.pipeline as pl
    again = []
    monkeypatch.setattr(pl.cv2, "VideoCapture", lambda s: again.append(s) or FakeCamera(1000))
    t0, times = time.time(), []
    for t, _ in pl.newest("rtsp://x", FakeCamera(20), 20, lambda: time.time() - t0 > 1.2, wait=0.05):
        times.append(t); assert time.time() - t0 - t < 0.15; time.sleep(0.1)      # slow computer, still up to date
    assert again == ["rtsp://x"] and times[-1] > 0.9 and len(times) < 15


def drawn_plate(lines, slope=0.0):
    img = np.full((60 * len(lines) + 20, 300, 3), 235, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (30, 60 * i + 55), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (20, 20, 20), 4)
    h, w = img.shape[:2]
    m = np.float32([[1, 0, 0], [slope, 1, 0]])
    return cv2.warpAffine(img, m, (w, h + int(slope * w)), borderValue=(235, 235, 235))

def text_height(img):
    from tvd.plate_ocr import _letter_edges
    r = _letter_edges(img).sum(1); i = np.nonzero(r > 0.2 * r.max())[0]
    return (i[-1] - i[0]) / img.shape[1]

@pytest.mark.parametrize("slope", [0.25, -0.25])
def test_sloped_plate_is_levelled(slope):
    from tvd.plate_ocr import level
    sloped = drawn_plate(["MH12AB1234"], abs(slope)); sloped = sloped if slope > 0 else sloped[:, ::-1].copy()
    assert text_height(level(sloped)[0]) < 0.6 * text_height(sloped)

@pytest.mark.parametrize("slope", [0.0, 0.2])
def test_one_line_and_two_lines_are_told_apart(slope):
    from tvd.plate_ocr import level, text_rows
    middle = lambda lines: text_rows(level(drawn_plate(lines, slope))[2])[3]
    assert middle(["MH12", "AB1234"]) < 0.5 and middle(["MH12AB1234"]) > 0.7

def test_the_cut_is_between_the_two_lines():
    from tvd.plate_ocr import HEIGHT, level, text_rows
    a, c, b, _ = text_rows(level(drawn_plate(["MH12", "AB1234"]))[2])
    assert a < c < b and abs(c / HEIGHT - 66 / 140) < 0.1                   # drawn with the gap near row 66 of 140

def test_two_lines_are_put_next_to_each_other():
    from tvd.plate_ocr import side_by_side
    top, bottom = np.zeros((40, 100, 3), np.uint8), np.zeros((50, 200, 3), np.uint8)
    assert side_by_side(top, bottom, same_width=True).shape == (50, 400, 3)
    assert side_by_side(top, bottom, same_width=False).shape == (48, 120 + 192, 3)

def test_plain_picture_without_text_does_not_crash():
    from tvd.plate_ocr import level, text_rows
    assert text_rows(level(np.full((60, 100, 3), 128, np.uint8))[2])[3] == 1.0

def unsure_first_letter(text, o):
    p = model_output(text); steps = np.nonzero(p[:, CHARS.index("D")] > 0.3)[0]
    first = [t for t in steps if t - steps[0] == list(steps).index(t)]
    p[first, CHARS.index("O")] = o; p[first, CHARS.index("D")] = 0.98 - o
    return p

def test_dd_with_a_district_that_does_not_exist_is_odisha():
    assert decode(unsure_first_letter("DD05AB1234", 0.001)).text == "OD05AB1234"

def test_dd_with_a_real_district_needs_better_evidence():
    assert decode(unsure_first_letter("DD02AB1234", 0.1)).text == "OD02AB1234"
    sure = decode(unsure_first_letter("DD02AB1234", 0.0))
    assert sure.text == "DD02AB1234" and sure.confidence <= 0.5

def test_dd_with_a_one_digit_district():
    from tvd.pipeline import READABLE; from tvd.plate_ocr import combine
    for t in ("DD3A1234", "DD3AB1234"):                                     # district 3 exists, so this is not Odisha
        r = decode(model_output(t)); assert r.text == t and r.confidence <= 0.5
        assert combine([r] * 11).confidence < READABLE                      # so the app leaves the plate empty
    assert decode(model_output("DD5AB1234")).text == "OD5AB1234"            # district 5 does not

def test_looks_that_disagree_lower_the_confidence():
    from tvd.plate_ocr import combine
    a, b = PlateRead("MH12AB1234", .9, True, ""), PlateRead("MH12AB1284", .9, True, "")
    assert combine([a, a]).confidence > 0.89 and combine([a, b]).confidence < 0.5
