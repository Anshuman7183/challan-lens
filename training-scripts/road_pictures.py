"""Download only the road pictures named in road_heads.csv. They are inside two very large zip files on Zenodo, so
this script asks the website for the few parts of the files it needs (about 440 MB instead of 177 GB).

    python training-scripts/road_pictures.py road-pictures
"""
import argparse, csv, http.client, io, time, urllib.error, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ZIPS = {"jodhpur": "https://zenodo.org/api/records/17258045/files/Multi-Modal%20Dataset.zip/content",
        "jodhpur-rain": "https://zenodo.org/api/records/17258045/files/Monocular%20Rain%20Data.zip/content",
        "chennai": "https://zenodo.org/api/records/21545806/files/train.zip/content"}


class Remote(io.RawIOBase):
    """A file on a website that can be read from any place in the middle."""
    def __init__(self, url):
        self.url, self.at = url, 0
        self.size = self.ask(0, 0)[1]

    def ask(self, first, last):
        """The bytes from first to last, and the size of the whole file. The website only allows some requests a minute."""
        for _ in range(12):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"}), timeout=100) as r:
                    return r.read(), int(r.headers["Content-Range"].split("/")[1])
            except urllib.error.HTTPError as e:
                if e.code != 429 and e.code < 500:
                    raise
                wait = int(e.headers.get("Retry-After") or 20)
            except (OSError, http.client.HTTPException):       # the connection broke off
                wait = 5
            time.sleep(wait + 1)
        raise SystemExit("The website does not answer. Start this script again later, it keeps the pictures it already has.")

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, into):
        if self.at >= self.size or not len(into):
            return 0
        got, _ = self.ask(self.at, min(self.size, self.at + len(into)) - 1)
        into[:len(got)] = got
        self.at += len(got)
        return len(got)


def saved_as(folder, place, picture):
    return Path(folder) / place / picture.rsplit("/", 1)[-1]


def wanted():
    with open(Path(__file__).with_name("road_heads.csv"), newline="") as f:
        return sorted({(r["place"], r["picture"]) for r in csv.DictReader(f)})


def fetch(job):
    folder, todo = job
    zips = {}
    for place, picture in todo:
        out = saved_as(folder, place, picture)
        if out.exists():
            continue
        if place not in zips:
            zips[place] = zipfile.ZipFile(io.BufferedReader(Remote(ZIPS[place]), 1 << 20))
        data = zips[place].read(picture)                    # checks the fingerprint (CRC) inside the zip
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part")
        part.write_bytes(data)
        part.replace(out)


if __name__ == "__main__":
    A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    A.add_argument("folder")
    folder, todo = A.parse_args().folder, wanted()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, [(folder, todo[i::8]) for i in range(8)]))
    print(len(todo), "pictures in", folder)
