"""Join the tracking-only baselines and RAP results into one tidy table."""
import csv
import json
from pathlib import Path
import sys


def collect(root):
    records = []
    masks = {}
    for folder in ("comparison","crossing","sustained"):
        path = root/folder
        meta = json.loads((path/"manifest.json").read_text())
        for row in json.loads((path/"summary.json").read_text()):
            if row["policy"] == "tracking":
                row["policy"] = "near" if folder=="comparison" else folder
            key = row["fault"], row["rate_pct"]
            mask = (row["n"], row["selected"], meta["seed"], meta["targets"])
            if masks.setdefault(key, mask) != mask:
                raise ValueError("unmatched replay settings")
            row.pop("routes")
            records.append(row)
    with (root/"accuracy.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
