"""The police review screen: python -m tvd.server"""
from __future__ import annotations
import asyncio, base64, csv, io, json, os, queue, secrets, socket, sys, threading, time, uuid, webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from .notify import channels, send
from .plate_ocr import is_valid_plate
from .rules import RULES, CameraSetup
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.getenv("TVD_MODELS", ROOT / "models"))
DATA = Path(os.getenv("TVD_DATA", ROOT / "data"))
DAYS = float(os.getenv("TVD_KEEP_DAYS", "30"))
MAX_MB = 500


def users() -> dict[str, str]:
    """TVD_USERS="ravi:password1,asha:password2" """
    return dict(u.split(":", 1) for u in os.getenv("TVD_USERS", "").split(",") if ":" in u)


class Hub:
    def __init__(self):
        self.subs: set[queue.Queue] = set()

    def push(self, kind, data):
        for q in list(self.subs):
            q.put((kind, data))


hub, jobs, work = Hub(), {}, queue.Queue()
store: Store = None
_pipe = None


def pipe():
    global _pipe
    if _pipe is None:
        from .detect import Analyser
        from .pipeline import Pipeline

        def alert(a):
            hub.push("alert", a); send(a, store)
        _pipe = Pipeline(Analyser(MODELS, int(os.getenv("TVD_THREADS", "4"))), store, alert)
    return _pipe


def worker():
    while True:
        j = work.get()
        if j is None:
            return
        job = jobs[j]
        if job["stop"]:
            continue

        def progress(f):
            if f - job["done"] >= 0.01 or f == 1:
                job["done"] = f; hub.push("job", public(job))
        try:
            job["state"] = "running"; hub.push("job", public(job))
            cam = CameraSetup(**job["cam"])
            if job["kind"] == "photo":
                img = cv2.imread(job["path"])
                if img is None:
                    raise ValueError("This picture could not be opened.")
                found = pipe().photo(img, cam)
            else:
                found = pipe().video(job["path"], cam, progress=progress, stop=lambda: job["stop"], live=job["kind"] == "live")
            job.update(state="stopped" if job["stop"] else "finished", found=len(found), done=1.0)
        except ValueError as e:
            job.update(state="failed", error=str(e))
        except Exception as e:
            job.update(state="failed", error=f"Something went wrong while checking this file ({type(e).__name__}).")
            import traceback; traceback.print_exc()
        finally:
            if job["kind"] != "live":
                Path(job["path"]).unlink(missing_ok=True)
        hub.push("job", public(job))


def public(j):
    return {k: j[k] for k in ("id", "name", "kind", "state", "done", "found", "error")}


@asynccontextmanager
async def life(app):
    global store
    store = Store(DATA)
    (DATA / "incoming").mkdir(exist_ok=True)
    store.purge(DAYS)
    threading.Thread(target=worker, daemon=True).start()

    async def daily():
        while True:
            await asyncio.sleep(86400); store.purge(DAYS)
    t = asyncio.create_task(daily())
    yield
    t.cancel(); work.put(None)
    for j in jobs.values():
        j["stop"] = True


app = FastAPI(lifespan=life, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def guard(req: Request, nxt):
    us = users()
    if us:
        name = None
        try:
            kind, val = req.headers.get("authorization", "").split(" ", 1)
            n, p = base64.b64decode(val).decode().split(":", 1)
            if kind.lower() == "basic" and n in us and secrets.compare_digest(p.encode(), us[n].encode()):
                name = n
        except ValueError:
            pass
        if not name:
            return Response("Sign in to continue.", 401, {"WWW-Authenticate": 'Basic realm="Traffic review"'})
        req.state.user = name
    else:
        if req.client and req.client.host not in ("127.0.0.1", "::1", "testclient"):
            return Response("Set TVD_USERS before opening this from another computer.", 403)
        req.state.user = "officer"
    # A page on another site must not be able to press buttons here with the officer's sign-in.
    if req.method not in ("GET", "HEAD") and req.headers.get("x-review") != "1":
        return Response("Request refused.", 403)
    r = await nxt(req)
    r.headers["Cache-Control"] = "no-store"
    r.headers["X-Frame-Options"] = "DENY"
    r.headers["X-Content-Type-Options"] = "nosniff"
    return r


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "page.html").read_text("utf-8")


@app.get("/api/state")
def state(req: Request):
    return {"user": req.state.user, "rules": {k: {"name": n, "section": s} for k, (n, s) in RULES.items()},
            "alerts": store.list(), "counts": store.counts(), "cameras": store.cameras(),
            "jobs": [public(j) for j in list(jobs.values())[-8:]], "channels": channels(), "keep_days": DAYS}


@app.get("/api/events")
async def events(req: Request):
    q: queue.Queue = queue.Queue()
    hub.subs.add(q)

    async def gen():
        try:
            yield ": hello\n\n"
            quiet = 0
            while not await req.is_disconnected():
                try:
                    kind, d = q.get_nowait()
                    yield f"event: {kind}\ndata: {json.dumps(d)}\n\n"; quiet = 0
                except queue.Empty:
                    await asyncio.sleep(0.25); quiet += 1
                    if quiet % 60 == 0:
                        yield ": still here\n\n"
        finally:
            hub.subs.discard(q)
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/evidence/{i}/{name}")
def evidence(i: int, name: str):
    a = store.get(i)
    if not a or name not in a["files"]:
        raise HTTPException(404, "No such picture.")
    return FileResponse(store.dir / "evidence" / a["files"][name], media_type="image/jpeg")


class Decision(BaseModel):
    status: str
    plate: str = Field("", max_length=20)
    reason: str = Field("", max_length=200)
    note: str = Field("", max_length=1000)


@app.post("/api/alerts/{i}")
def decide(i: int, d: Decision, req: Request):
    a = store.get(i)
    if not a:
        raise HTTPException(404, "This alert no longer exists.")
    if d.status not in ("confirmed", "rejected", "new"):
        raise HTTPException(400, "Unknown decision.")
    plate = "".join(c for c in d.plate.upper() if c.isalnum())
    if d.status == "confirmed":
        if not is_valid_plate(plate):
            raise HTTPException(400, "Type a complete Indian number plate before confirming, for example MH 12 AB 1234.")
        if not store.evidence_ok(i):
            raise HTTPException(409, "The evidence pictures changed after the alert was made, so it can't be confirmed.")
    if d.status == "rejected" and not d.reason:
        raise HTTPException(400, "Choose a reason for rejecting.")
    a = store.decide(i, d.status, req.state.user, plate or a["plate"], d.reason, d.note)
    hub.push("alert", a)
    return a


@app.get("/api/export.csv")
def export(req: Request):
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(["alert", "date and time", "video time (s)", "camera", "place", "violation", "MV Act section (officer to verify)",
                "vehicle", "plate", "confirmed by", "confirmed at", "note", "scene picture sha256"])
    safe = lambda s: "'" + s if str(s)[:1] in "=+-@\t\r" and s else s         # spreadsheets must not run it as a formula
    stamp = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
    for a in store.list("confirmed", 100000):
        w.writerow([a["id"], stamp(a["created"]), "" if a["video_time"] is None else round(a["video_time"], 1), safe(a["camera"]),
                    safe(a["place"]), *RULES[a["rule"]], a["vehicle"], a["plate"], safe(a["officer"]), stamp(a["decided"]),
                    safe(a["note"]), a["hashes"].get("scene", "")])
    store.log(req.state.user, "exported confirmed list")
    return Response(f.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=confirmed-violations.csv"})


Point = tuple[float, float]


class Cam(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    place: str = Field("", max_length=200)
    stop_line: tuple[Point, Point] | None = None
    signal_box: tuple[Point, Point] | None = None
    flow: tuple[Point, Point] | None = None
    rules: list[str] = Field(default_factory=lambda: list(RULES))


@app.post("/api/cameras")
def save_camera(c: Cam, req: Request, id: int | None = None):
    c.rules = [r for r in c.rules if r in RULES]
    i = store.save_camera(c.model_dump(), id)
    store.log(req.state.user, "camera saved", None, camera=i, name=c.name)
    return {"id": i, **c.model_dump()}


def _cam(i):
    c = next((c for c in store.cameras() if c["id"] == i), None)
    return {k: v for k, v in c.items() if k != "id"} if c else {"name": "No camera chosen"}


def _start(kind, name, path, cam):
    j = uuid.uuid4().hex[:8]
    jobs[j] = {"id": j, "name": name, "kind": kind, "path": path, "cam": cam, "state": "waiting", "done": 0.0,
               "found": None, "error": "", "stop": False}
    work.put(j)
    return public(jobs[j])


@app.post("/api/check")
async def check(req: Request, file: UploadFile = File(...), camera: int | None = Form(None)):
    ext = Path(file.filename or "").suffix.lower()
    kind = "photo" if ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp") else "video" if ext in (".mp4", ".avi", ".mov", ".mkv", ".webm") else None
    if not kind:
        raise HTTPException(400, "Choose a picture (JPG, PNG, WEBP) or a video (MP4, AVI, MOV, MKV, WEBM).")
    p, n = DATA / "incoming" / (uuid.uuid4().hex + ext), 0
    with open(p, "wb") as f:
        while b := await file.read(1 << 20):
            n += len(b)
            if n > MAX_MB << 20:
                f.close(); p.unlink(); raise HTTPException(413, f"This file is larger than {MAX_MB} MB.")
            f.write(b)
    name = Path(file.filename).name
    store.log(req.state.user, "file checked", None, file=name)
    return _start(kind, name, str(p), _cam(camera))


class Live(BaseModel):
    url: str = Field(max_length=500)
    camera: int


@app.post("/api/live")
def live(d: Live, req: Request):
    if not d.url.lower().startswith(("rtsp://", "rtsps://")):
        raise HTTPException(400, "The address must start with rtsp://")
    cam = _cam(d.camera)
    store.log(req.state.user, "live camera started", None, name=cam["name"])
    return _start("live", cam["name"] + " (live)", d.url, cam)


@app.post("/api/jobs/{j}/stop")
def stop(j: str):
    if j not in jobs:
        raise HTTPException(404, "This check no longer exists.")
    jobs[j]["stop"] = True
    if jobs[j]["state"] == "waiting":
        jobs[j]["state"] = "stopped"
    return public(jobs[j])


@app.post("/api/frame")
async def frame(file: UploadFile = File(...)):
    """First picture of a video, to draw the camera setup on."""
    ext = Path(file.filename or "").suffix.lower()
    p = DATA / "incoming" / (uuid.uuid4().hex + (ext if ext.isascii() and ext[1:].isalnum() else ""))
    p.write_bytes(await file.read(MAX_MB << 20))
    try:
        img = cv2.imread(str(p))
        if img is None:
            ok, img = cv2.VideoCapture(str(p)).read()
            if not ok:
                raise HTTPException(400, "No picture could be read from this file.")
    finally:
        p.unlink(missing_ok=True)
    k = min(1, 1600 / img.shape[1])
    return Response(cv2.imencode(".jpg", cv2.resize(img, None, fx=k, fy=k))[1].tobytes(), media_type="image/jpeg")


@app.get("/api/health")
def health():
    return JSONResponse({"history_intact": store.history_ok()})


def free_port(host, first=8000):
    """The first port from 8000 on that no other program is using."""
    for port in range(first, first + 50):
        with socket.socket() as s:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):       # else Windows may share a port that is taken
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port found between {first} and {first + 49}. Close another program and try again.")


def open_when_ready(server, address):
    while not server.started:
        time.sleep(0.1)
    webbrowser.open(address)


def main():
    import uvicorn
    host = os.getenv("TVD_HOST", "127.0.0.1")
    if host != "127.0.0.1" and not users():
        raise SystemExit("Set TVD_USERS (name:password) before opening the app to other computers.")
    port = int(os.getenv("PORT") or free_port(host))
    address = f"http://localhost:{port}"
    print(f"Open {address}", flush=True)
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    if "--open" in sys.argv:                                 # start.bat: show the page once it can answer
        threading.Thread(target=open_when_ready, args=(server, address), daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    if not server.started:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
