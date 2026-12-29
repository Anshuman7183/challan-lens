"""Sends alerts out of the app: Telegram and a webhook. Both are off until they are set up."""
from __future__ import annotations
import json, os, threading, urllib.request, uuid
from pathlib import Path
from .plate_ocr import pretty
from .rules import RULES


def message(a: dict) -> str:
    plate = pretty(a["plate"]) if a["plate"] else "not readable, please check"
    lines = [f"Possible violation: {RULES[a['rule']][0]}", f"Plate: {plate}", f"Vehicle: {a['vehicle']}", f"Camera: {a['camera']}"]
    if a["place"]:
        lines.append(f"Place: {a['place']}")
    return "\n".join(lines + [f"Alert {a['id']}. An officer must confirm it before any challan."])


def _telegram(token, chat, a, folder):
    pic = Path(folder) / "evidence" / a["files"]["vehicle"]
    b = uuid.uuid4().hex
    part = lambda k, v: f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    body = (part("chat_id", chat) + part("caption", message(a)) +
            f'--{b}\r\nContent-Disposition: form-data; name="photo"; filename="v.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()
            + pic.read_bytes() + f"\r\n--{b}--\r\n".encode())
    urllib.request.urlopen(urllib.request.Request(f"https://api.telegram.org/bot{token}/sendPhoto", body,
                           {"Content-Type": f"multipart/form-data; boundary={b}"}), timeout=15).read()


def _webhook(url, a):
    data = {k: a[k] for k in ("id", "created", "camera", "place", "rule", "vehicle", "plate", "plate_conf", "status")}
    urllib.request.urlopen(urllib.request.Request(url, json.dumps(data).encode(),
                           {"Content-Type": "application/json"}), timeout=15).read()


def channels() -> list[str]:
    out = []
    if os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"):
        out.append("Telegram")
    if os.getenv("ALERT_WEBHOOK_URL"):
        out.append("webhook")
    return out


def send(a: dict, store):
    """Never blocks or breaks detection. Failures are written to the history."""
    def go(name, fn, *args):
        try:
            fn(*args); store.log("system", "sent", a["id"], to=name)
        except Exception as e:                      # the token is part of the address, so never log the address
            store.log("system", "sending failed", a["id"], to=name, error=type(e).__name__)
    if "Telegram" in channels():
        threading.Thread(target=go, args=("Telegram", _telegram, os.environ["TELEGRAM_BOT_TOKEN"],
                                          os.environ["TELEGRAM_CHAT_ID"], a, store.dir), daemon=True).start()
    if "webhook" in channels():
        threading.Thread(target=go, args=("webhook", _webhook, os.environ["ALERT_WEBHOOK_URL"], a), daemon=True).start()
