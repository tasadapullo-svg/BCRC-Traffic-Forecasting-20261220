"""Check original inputs and optionally fetch the four public Zenodo files."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fetch", action="store_true", help="Download missing Zenodo files")
parser.add_argument("--radar", action="store_true", help="Also check seven original R3 radar files")
args = parser.parse_args()

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

with (root / "inputs.csv").open(newline="") as manifest:
    for row in csv.DictReader(manifest):
        path = root / row["path"]
        radar = "radar" in path.parts
        if radar and not args.radar:
            continue
        if not path.exists() and args.fetch and not radar:
            path.parent.mkdir(parents=True, exist_ok=True)
            url = "https://zenodo.org/records/5724362/files/" + path.name + "?download=1"
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                part = Path(tmp) / path.name
                with urlopen(url, timeout=120) as source, part.open("wb") as target:
                    shutil.copyfileobj(source, target)
                if digest(part) != row["sha256"]:
                    raise SystemExit(f"Download failed verification: {path.name}")
                part.rename(path)
        if not path.is_file() or digest(path) != row["sha256"]:
            raise SystemExit(f"Missing or different input: {path}")
        print("Verified", row["path"])
