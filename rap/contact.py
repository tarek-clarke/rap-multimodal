"""Transform paired player observations into simple proximity evidence."""
import argparse
import json
import math
from pathlib import Path

from .core import load


def vector(v, n):
    if len(v) != n or not all(type(x) in (float, int) and math.isfinite(x) for x in v):
        raise ValueError("expected finite coordinates")
    return v


def proximity(kind, a, b):
    if kind == "xy_m":
        distance = math.dist(vector(a, 2), vector(b, 2))
        return "tracking", max(0, 1-distance/2)
    if kind != "boxes":
        raise ValueError("expected boxes or xy_m")
    x, y, w, h = vector(a, 4)
    u, v, s, t = vector(b, 4)
    if min(w, h, s, t) <= 0:
        raise ValueError("invalid box")
    width = max(0, min(x+w, u+s)-max(x, u))
    height = max(0, min(y+h, v+t)-max(y, v))
    overlap = width*height / min(w*h, s*t)
    return "video", min(1, 2*overlap)


def matched_tracks(row, pair):
    if len(set(pair)) != 2:
        raise ValueError("specify two distinct track IDs")
    tracks = {p["id"]: p for p in row["people"]}
    if not all(i in tracks for i in pair):
        return None
    a, b = (tracks[i] for i in pair)
    return convert(dict(row, kind="boxes", a=a["box"], b=b["box"],
                        quality=min(row["quality"], a["confidence"], b["confidence"])))


def convert(row):
    if row["kind"] not in ("boxes", "xy_m"):
        return row
    channel, p = proximity(row["kind"], row["a"], row["b"])
    return {**{k: row[k] for k in ("game", "source", "task", "time_ms", "available_ms", "quality")},
            "kind": "signal", "channel": channel, "score": p}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One fixed player pair per game file")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tracks", type=Path)
    parser.add_argument("--pair", type=int, nargs=2)
    args = parser.parse_args()
    rows = [convert(json.loads(line)) for line in args.input.read_text().splitlines()]
    if args.tracks or args.pair:
        if not (args.tracks and args.pair) or len({r["game"] for r in rows}) != 1:
            parser.error("use --tracks and --pair with one game's windows")
        for line in args.tracks.read_text().splitlines():
            track = json.loads(line)
            if track["game"] == rows[0]["game"]:
                signal = matched_tracks(track, args.pair)
                if signal:
                    rows.append(signal)
    raw = "".join(json.dumps(r, allow_nan=False)+"\n" for r in rows)
    load(raw.encode())
    with args.output.open("x") as out:
        out.write(raw)
