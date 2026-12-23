"""Freeze Big Data Cup records into deterministic, task-specific inputs."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

from .__main__ import dump
from .core import load


def window(period, clock):
    if period not in ("1","2","3"):
        return None
    try:
        m, s = map(int, clock.split(":"))
    except ValueError:
        return None
    if not (0 <= m <= 20 and 0 <= s < 60 and 60*m+s <= 1200):
        return None
    return (int(period)-1)*240 + min(239, (1200-60*m-s)//5)


def events(path, game, split, timeline):
    positives = Counter()
    overtime = 0
    with path.open(encoding="utf-8-sig") as f:
        for ordinal, row in enumerate(csv.DictReader(f)):
            idx = window(row["Period"], row["Clock"])
            timeline.append(dump(dict(game=game, split=split, ordinal=ordinal,
                                      regulation_window=idx, event=row)))
            if row["Event"] != "Zone Entry":
                continue
            if row["Period"] in ("4","OT"):
                overtime += 1
                continue
            if idx is None:
                raise ValueError(f"invalid event clock in {path}")
            positives[idx] += 1
    return positives, overtime


def tracks(paths, stats, spatial, mask=None):
    by_window = defaultdict(list)
    for path in paths:
        with path.open(encoding="utf-8-sig") as f:
            stream = csv.reader(f)
            header = next(stream)
            x = header.index("Rink Location X (Feet)")
            y = header.index("Rink Location Y (Feet)")
            previous = None
            for row in stream:
                if not row:
                    continue
                if mask:
                    key = (row[1], row[0])
                    if key != previous:
                        previous = key
                        hidden = mask(*key)
                        stats["frames"] += 1
                        stats["hidden_frames"] += int(hidden)
                    if hidden:
                        continue
                idx = window(row[1], row[2])
                channel = row[3] if row[3] == "Puck" else row[4]
                if idx is not None and channel in ("Puck", "Home", "Away"):
                    try:
                        px, py = float(row[x]), float(row[y])
                    except ValueError:
                        pass
                    else:
                        if abs(px) <= 100 and abs(py) <= 42.5:
                            spatial[idx][channel].append((px, py))
                if row[3] != "Puck":
                    continue
                if idx is None:
                    stats["excluded_puck_clock_or_period"] += 1
                    continue
                try:
                    pos = float(row[x])
                except ValueError:
                    pos = math.nan
                if not math.isfinite(pos) or abs(pos) > 100:
                    pos = None
                    stats["missing_or_invalid_puck_x"] += 1
                frame = int(row[0].rsplit("_", 1)[1])
                by_window[idx].append((frame, pos))
    return by_window


def estimates(seq):
    # Absolute rink x (feet) removes the camera direction. Do not bridge gaps.
    known = [abs(x) for _, x in seq if x is not None]
    if not known:
        return {}
    pairs = [(i, abs(a), abs(b)) for (i,a),(j,b) in zip(seq,seq[1:])
             if j == i+1 and a is not None and b is not None]
    quality = len(known)/len(seq)
    near = min(abs(x-25) for x in known) <= 3
    out = {"near": (float(near), quality)}
    if pairs:
        crossing = any(a < 25 <= b for _,a,b in pairs)
        out["crossing"] = (float(crossing), quality)
        out["sustained"] = (float(any(
            a < 25 <= b and i+3 < len(pairs) and
            all(j == frame+k and v >= 25 for k,(j,_,v)
                in enumerate(pairs[i+1:i+4], 1))
            for i,(frame,a,b) in enumerate(pairs))), quality)
    return out


def freeze(root, out, frame_mask=None):
    manifest = root/"manifest.json"
    entries = json.loads(manifest.read_bytes())
    for item in entries:
        path = (root/item["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"input mismatch: {path}")
    files = {p.relative_to(root).as_posix() for p in root.rglob("*")
             if p.suffix in (".csv",".json") and p != manifest}
    if files != {e["path"] for e in entries if e["path"].endswith((".csv",".json"))}:
        raise ValueError("untracked or missing source files")
    out.mkdir(parents=True, exist_ok=False)
    audit = {}
    timeline = []
    from .game_events import geometry
    features = []
    lines = {name: [] for name in ("near","crossing","sustained")}
    for season, split, expected in [("2025","train",3), ("2026","test",10)]:
        games = sorted((root/season).glob("*Events.csv"))
        if len(games) != expected:
            raise ValueError(f"unexpected {season} game count")
        for path in games:
            game = path.name.removesuffix("Events.csv")
            paths = sorted(path.parent.glob(game+"Tracking*.csv"))
            labels, ot = events(path, game.rstrip(".-"), split, timeline)
            stats = Counter(entries=sum(labels.values()), positive_windows=len(labels),
                            excluded_ot_entries=ot, windows=720)
            spatial = defaultdict(lambda: defaultdict(list))
            mask = None
            if split == "test" and frame_mask:
                mask = lambda period, image: frame_mask(game, period, image)
            points = tracks(paths, stats, spatial, mask)
            if not points and not mask:
                raise ValueError(f"no puck clocks: {game}")
            meta = dict(source="observed", game=game.rstrip(".-"), task="zone_entry")
            for idx in range(720):
                features.append(dump(dict(game=meta["game"], split=split, regulation_window=idx,
                                          channels=geometry(spatial[idx]))))
                end = (idx+1)*5000
                record = dump(dict(meta, kind="window", split=split, start_ms=end-5000,
                                   end_ms=end, label=int(idx in labels)))
                scores = estimates(sorted(points[idx]))
                for name, rows in lines.items():
                    rows.append(record)
                    if name in scores:
                        stats[name] += 1
                        p,q = scores[name]
                        rows.append(dump(dict(meta, kind="signal", channel="tracking",
                                              time_ms=end-1, available_ms=end, score=p, quality=q)))
            audit[game] = dict(stats, split=split)
    (out/"events.jsonl").write_text("\n".join(timeline)+"\n")
    (out/"geometry.jsonl").write_text("\n".join(features)+"\n")
    if frame_mask:
        (out/"coverage.json").write_text(json.dumps(audit, indent=2))
        return
    for name, rows in lines.items():
        raw = ("\n".join(rows)+"\n").encode()
        load(raw)
        load(raw, "train")
        (out/f"{name}.jsonl").write_bytes(raw)
    shots = sorted((root/"2027").rglob("*.json"))
    if len(shots) != 81:
        raise ValueError("expected 81 shot files")
    frames = 0
    with (out/"shots.jsonl").open("x") as f:
        for path in shots:
            shot = json.loads(path.read_bytes())
            if shot["metadata"]["puck_sampling_rate__hz"] != 60:
                raise ValueError("expected 60 Hz")
            for r in shot["tracking"]:
                data = r["data"]
                print(dump(dict(shot=path.stem, frame=r["frame"], puck=data["puck"],
                                velocity=data["puck_velocity"])), file=f)
                frames += 1
    hashes = {p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.jsonl"))}
    report = dict(games=audit, shots=len(shots), frames=frames, sha256=hashes,
                  source_manifest_sha256=sha256(manifest.read_bytes()).hexdigest())
    (out/"freeze.json").write_text(json.dumps(report, indent=2))
    print(f"{len(games)} test games, {frames} goalie-session frames: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/stathletes"))
    args = parser.parse_args()
    freeze(args.root, args.out)
