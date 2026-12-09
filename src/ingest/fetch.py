"""Usage: python -m src.ingest.fetch config/brazil.yaml"""
import sys, yaml, pathlib
from .manifest import download, record

def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    for kind, s in cfg["sources"].items():
        if "url" in s:
            download(s["url"], s["file"], s["name"])
        elif "file" in s and pathlib.Path(s["file"]).exists():
            record(s["file"], s["name"])          # manually placed file
        else:
            print(f"[todo] {cfg['country']}/{kind}: {s.get('status', 'file missing')}")

if __name__ == "__main__":
    main(sys.argv[1])
