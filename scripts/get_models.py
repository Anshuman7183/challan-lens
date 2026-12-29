"""Downloads the four big model files from this project's GitHub release into the models folder.

    python scripts/get_models.py

Uses only Python's standard library. Files that are already there and correct are not
downloaded again, so it also works offline once everything is in place.
"""
from __future__ import annotations
import hashlib
import http.client
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RELEASES = "https://github.com/Anshuman7183/challan-lens/releases/download"
NEWER = {"plate_ocr.onnx": "models-v2"}      # every other file is still the one in models-v1
FOLDER = Path(os.getenv("TVD_MODELS", Path(__file__).resolve().parent.parent / "models"))   # same as the app
FILES = {      # name: SHA-256 fingerprint
    "features.onnx": "6266c3cd72db6953cecdcbfeab9422a9f783d96f1a4e296ba70ffbac43b54a18",
    "plate_finder.onnx": "888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8",
    "plate_ocr.onnx": "88aa1b8c532d7ee06b24ccf883197f243e075cd480e11ea3a24702eb1ef7a13b",
    "road_users.onnx": "cd8a49a945feda6d28c6304ae8ae85c2759ba1d78a5a83a22c5ce8db82ef7238",
}
BLOCK = 1 << 20
TRIES = 3           # a download that breaks off is started again
WAIT = 2            # seconds before the next try


class Problem(Exception):
    """Something the user has to know about, already in plain words."""


def fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(BLOCK):
            h.update(b)
    return h.hexdigest()


def download(url: str, part: Path, name: str, timeout: float) -> str:
    """Saves the address to `part` and returns the fingerprint of what arrived."""
    h, got = hashlib.sha256(), 0
    show = sys.stdout.isatty()
    with urllib.request.urlopen(url, timeout=timeout) as r, open(part, "wb") as f:
        size = int(r.headers.get("Content-Length") or 0)
        while b := r.read(BLOCK):
            f.write(b); h.update(b); got += len(b)
            if show and size:
                print(f"\r{name}: {got * 100 // size}% of {size / 1e6:.0f} MB", end="", flush=True)
    if show and size:
        print()
    if got < size:
        raise ConnectionError("the download stopped early")
    return h.hexdigest()


def download_patiently(url: str, part: Path, name: str, timeout: float) -> str:
    """Like download, but starts again when the connection breaks off on the way."""
    for n in range(1, TRIES + 1):
        try:
            return download(url, part, name, timeout)
        except (ConnectionError, TimeoutError, http.client.HTTPException):
            if n == TRIES:
                raise
            print(f"{name}: the connection broke off. Trying again ({n + 1} of {TRIES}).")
            time.sleep(WAIT)


def get(name: str, sha: str, folder: Path, base: str, timeout: float = 30) -> str:
    """Makes sure one file is there and correct. Returns 'already there' or 'downloaded'."""
    path, part = folder / name, folder / (name + ".part")
    if path.exists():
        if fingerprint(path) == sha:
            return "already there"
        print(f"{name}: the file on this computer is damaged or out of date. Deleting it and downloading it again.")
        path.unlink()
    try:
        got = download_patiently(f"{base}/{name}", part, name, timeout)
        if got != sha:
            raise Problem(f"{name}: the downloaded file is not the expected one, so it was deleted.\n"
                          f"  expected {sha}\n  received {got}")
        part.replace(path)
    except urllib.error.HTTPError as e:
        raise Problem(f"{name}: the server answered with error {e.code}. The file may have been moved.\n  {base}/{name}")
    except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as e:
        raise Problem(f"{name}: could not be downloaded. Check the internet connection and start again.\n"
                      f"  {getattr(e, 'reason', None) or e or type(e).__name__}")
    except OSError as e:
        raise Problem(f"{name}: could not be saved in {folder}. Check the free disk space.\n  {e}")
    finally:
        part.unlink(missing_ok=True)
    return "downloaded"


def get_all(folder: Path = FOLDER, base: str | None = None, files: dict[str, str] = FILES) -> bool:
    """Checks every file. One bad file does not stop the others. True if all are correct."""
    folder.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, sha in files.items():
        try:
            print(f"{name}: {get(name, sha, folder, base or RELEASES + '/' + NEWER.get(name, 'models-v1'))}")
        except Problem as e:
            ok = False
            print(e)
    print("All model files are ready." if ok else "Some model files are missing, so the app cannot start yet.")
    return ok


if __name__ == "__main__":
    sys.exit(0 if get_all() else 1)
