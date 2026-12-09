"""Stage A helpers: download with provenance, never edit raw files."""
import csv, hashlib, datetime as dt, pathlib, urllib.request

MANIFEST = pathlib.Path("data/manifest.csv")
FIELDS = ["file", "source", "url", "version", "download_date", "sha256", "produced_by"]

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()

def record(path, source, url="", version="", produced_by="manual"):
    path = pathlib.Path(path)
    new = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(dict(file=str(path), source=source, url=url, version=version,
                        download_date=dt.date.today().isoformat(),
                        sha256=sha256(path), produced_by=produced_by))

def download(url, dest, source, version=""):
    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():          # raw files are immutable
        urllib.request.urlretrieve(url, dest)
    record(dest, source, url, version, produced_by="src/ingest/manifest.py:download")
    return dest
