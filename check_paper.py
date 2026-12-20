"""Check archived figures, regenerated tables and outage estimates."""
from pathlib import Path
import csv
import hashlib
import json
import math
from PIL import Image, ImageChops

root = Path(__file__).resolve().parent
paper = root / "paper"
result = root / "generated/SCI_R2"
review = root / "results_step4_final_package/review7"

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def check(condition, label):
    if not condition:
        raise ValueError(label)

figures = rows(paper / "audit/files.csv")
check(len(figures) == 7, "figure count")
for entry in figures:
    name = entry["file"]
    check(hashlib.sha256((paper / name).read_bytes()).hexdigest() == entry["sha256"], name)
    with Image.open(paper / name) as a, Image.open(result / name) as b:
        check(a.size == b.size, name)
        check(ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox() is None, name)
print("Verified seven archived checksums and seven rendered RGB images.")
for path in sorted((paper / "audit").glob("*.csv")):
    if path.name in ("files.csv", "outage.csv"):
        continue
    check(rows(path) == rows(result / "audit" / path.name), path.name)
    print("Matched", path.name)
outage = rows(paper / "audit/outage.csv")
for row in outage:
    path = review / f"seed_{row['dataset']}_12_{row['removed']}.json"
    values = [r["L_eng_net"] for r in json.loads(path.read_text())[row["method"]]]
    check(values == [float(row[f"seed{i}"]) for i in range(1,4)], row)
    check(math.isclose(sum(values)/3, float(row["mean"]), abs_tol=1e-12), row)
print("Verified", len(outage), "outage rows against three seeds each.")
