"""Keeps alerts, evidence and a history of every action in one SQLite file."""
from __future__ import annotations
import hashlib, json, sqlite3, threading, time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras(id INTEGER PRIMARY KEY, setup TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY, created REAL, camera TEXT, place TEXT, rule TEXT, vehicle TEXT,
  chance REAL, plate TEXT, plate_conf REAL, plate_frames INTEGER, video_time REAL,
  status TEXT DEFAULT 'new', officer TEXT, decided REAL, reason TEXT, note TEXT, files TEXT, hashes TEXT);
CREATE TABLE IF NOT EXISTS history(
  id INTEGER PRIMARY KEY, at REAL, who TEXT, action TEXT, alert INTEGER, detail TEXT, prev TEXT, hash TEXT);
"""


class Store:
    def __init__(self, folder):
        self.dir = Path(folder)
        (self.dir / "evidence").mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.dir / "alerts.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def _q(self, sql, *args):
        """All reads go through the lock: two threads on one connection can take each other's rows."""
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    # history: every line carries the hash of the line before, so a changed or missing line shows up
    def log(self, who, action, alert=None, **detail):
        with self.lock, self.db:
            last = self.db.execute("SELECT hash FROM history ORDER BY id DESC LIMIT 1").fetchone()
            prev, at, d = last["hash"] if last else "", time.time(), json.dumps(detail, sort_keys=True)
            h = hashlib.sha256(f"{prev}|{at!r}|{who}|{action}|{alert}|{d}".encode()).hexdigest()
            self.db.execute("INSERT INTO history(at,who,action,alert,detail,prev,hash) VALUES(?,?,?,?,?,?,?)",
                            (at, who, action, alert, d, prev, h))

    def history_ok(self) -> bool:
        prev = ""
        for r in self._q("SELECT * FROM history ORDER BY id"):
            h = hashlib.sha256(f"{prev}|{r['at']!r}|{r['who']}|{r['action']}|{r['alert']}|{r['detail']}".encode())
            if r["prev"] != prev or r["hash"] != h.hexdigest():
                return False
            prev = r["hash"]
        return True

    def add(self, pictures: dict[str, bytes], **a) -> int:
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO alerts(created,camera,place,rule,vehicle,chance,plate,plate_conf,plate_frames,video_time)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                (a.get("created", time.time()), a["camera"], a["place"], a["rule"], a["vehicle"], a["chance"],
                 a["plate"], a["plate_conf"], a["plate_frames"], a["video_time"]))
            i = cur.lastrowid
            files, hashes = {}, {}
            for name, data in pictures.items():
                f = f"{i}-{name}.jpg"
                (self.dir / "evidence" / f).write_bytes(data)
                files[name], hashes[name] = f, hashlib.sha256(data).hexdigest()
            self.db.execute("UPDATE alerts SET files=?, hashes=? WHERE id=?", (json.dumps(files), json.dumps(hashes), i))
        self.log("system", "alert created", i, rule=a["rule"], plate=a["plate"], hashes=hashes)
        return i

    @staticmethod
    def _row(r):
        d = dict(r)
        d["files"], d["hashes"] = json.loads(d["files"] or "{}"), json.loads(d["hashes"] or "{}")
        return d

    def get(self, i):
        r = self._q("SELECT * FROM alerts WHERE id=?", i)
        return self._row(r[0]) if r else None

    def list(self, status=None, limit=200):
        q, p = "SELECT * FROM alerts", []
        if status:
            q += " WHERE status=?"; p.append(status)
        return [self._row(r) for r in self._q(q + " ORDER BY id DESC LIMIT ?", *p, limit)]

    def counts(self):
        return {r[0]: r[1] for r in self._q("SELECT status, count(*) FROM alerts GROUP BY status")}

    def decide(self, i, status, officer, plate, reason="", note=""):
        with self.lock:
            old = self.get(i)
            with self.db:
                self.db.execute("UPDATE alerts SET status=?,officer=?,decided=?,plate=?,reason=?,note=? WHERE id=?",
                                (status, officer, time.time(), plate, reason, note, i))
            self.log(officer, status, i, plate_before=old["plate"], plate_after=plate, reason=reason, note=note)
        return self.get(i)

    def recent_same(self, camera, rule, plate, since):
        return bool(self._q("SELECT id FROM alerts WHERE camera=? AND rule=? AND plate=? AND plate<>'' AND created>?",
                            camera, rule, plate, since))

    def evidence_ok(self, i) -> bool:
        a = self.get(i)
        for name, f in a["files"].items():
            p = self.dir / "evidence" / f
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != a["hashes"][name]:
                return False
        return True

    def purge(self, days: float):
        """Delete pictures of alerts that no officer confirmed, once they are older than `days`."""
        cut, n = time.time() - days * 86400, 0
        for a in self._q("SELECT * FROM alerts WHERE status<>'confirmed' AND created<?", cut):
            for f in json.loads(a["files"] or "{}").values():
                (self.dir / "evidence" / f).unlink(missing_ok=True)
            with self.lock, self.db:
                self.db.execute("DELETE FROM alerts WHERE id=?", (a["id"],))
            self.log("system", "deleted after time limit", a["id"], days=days); n += 1
        return n

    def cameras(self):
        return [{"id": r["id"], **json.loads(r["setup"])} for r in self._q("SELECT * FROM cameras ORDER BY id")]

    def save_camera(self, setup: dict, i=None):
        with self.lock, self.db:
            if i:
                self.db.execute("UPDATE cameras SET setup=? WHERE id=?", (json.dumps(setup), i))
            else:
                i = self.db.execute("INSERT INTO cameras(setup) VALUES(?)", (json.dumps(setup),)).lastrowid
        return i
