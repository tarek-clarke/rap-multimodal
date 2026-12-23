"""Held-out multi-label event reconstruction from within-window geometry."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
import time

from .core import metrics
from .measure import latency

EVENTS = ("Zone Entry", "Play", "Incomplete Play", "Shot", "Goal", "Takeaway",
          "Puck Recovery", "Dump In/Out", "Faceoff Win", "Penalty Taken")
CHANNELS = ("Puck", "Home", "Away")


def geometry(points):
    result = {}
    for name in CHANNELS:
        pairs = points.get(name)
        if not pairs:
            continue
        values = [len(pairs)]
        for axis in zip(*pairs):
            values.extend((min(axis), max(axis), sum(axis)/len(axis),
                           sum(map(abs, axis))/len(axis)))
        result[name] = values
    return result


def tags(row):
    event = row["Event"]
    if event not in EVENTS:
        raise ValueError(f"unknown event: {event}")
    yield event
    if event in ("Play", "Incomplete Play"):
        yield "Pass attempt"
        yield "Pass type: " + row["Detail_1"]
    elif event in ("Shot", "Goal"):
        yield "Shot attempt"
        yield "Shot type: " + row["Detail_1"]
        yield "Destination: " + row["Detail_2"]
        for field, name in (("Detail_3","Traffic"), ("Detail_4","One timer")):
            value = row[field].strip().lower()
            if value in ("1","t","true"):
                yield name
            elif value not in ("0","f","false"):
                raise ValueError(f"unknown {name} flag")
    elif event in ("Zone Entry","Dump In/Out","Penalty Taken"):
        yield event + ": " + row["Detail_1"]


def labels(records):
    windows = defaultdict(Counter)
    counts = defaultdict(Counter)
    for r in records:
        idx = r["regulation_window"]
        group = r["split"] if idx is not None else "excluded"
        names = list(tags(r["event"]))
        counts[group].update(names)
        if idx is not None:
            windows[r["game"],idx].update(names)
    return windows, counts


def evaluate(folder, out):
    from sklearn.ensemble import RandomForestClassifier
    out.mkdir(exist_ok=False)
    with (folder/"events.jsonl").open() as f:
        truth, counts = labels(map(json.loads, f))
    (out/"counts.json").write_text(json.dumps(counts, indent=2))
    rows = [json.loads(line) for line in (folder/"geometry.jsonl").read_text().splitlines()]
    train, test = ([r for r in rows if r["split"] == s] for s in ("train","test"))
    if {r["game"] for r in train} & {r["game"] for r in test}:
        raise ValueError("game leakage")
    def target(r):
        return truth[r["game"], r["regulation_window"]]
    summaries = []
    with (out/"predictions.jsonl").open("x") as log:
        for mode, channels in (("puck", CHANNELS[:1]), ("players", CHANNELS[1:]),
                               ("combined", CHANNELS)):
            def vector(r):
                return [v for c in channels for v in r["channels"].get(c, [0]*9)]
            fit = [r for r in train if any(vector(r))]
            available = [i for i,r in enumerate(test) if any(vector(r))]
            if not fit or not available:
                raise ValueError(f"missing {mode} tracking")
            names = sorted(counts["train"])
            y = [[int(target(r)[name] > 0) for name in names] for r in fit]
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
            model.fit([vector(r) for r in fit], y)
            scores, times = {}, []
            for start in range(0,len(available),128):
                batch = available[start:start+128]
                X = [vector(test[i]) for i in batch]
                tic = time.perf_counter_ns()
                probs = model.predict_proba(X)
                times.append(time.perf_counter_ns()-tic)
                for j,i in enumerate(batch):
                    scores[i] = {name: float(p[j,-1]) if classes[-1] == 1 else 0.
                                 for name,p,classes in zip(names,probs,model.classes_)}
            for i,r in enumerate(test):
                print(json.dumps(dict(game=r["game"], regulation_window=r["regulation_window"],
                                      mode=mode, scores=scores.get(i))), file=log)
            timing = {"batch_"+k:v for k,v in latency(times).items()}
            for name in sorted(set(EVENTS) | set(names) | counts["test"].keys() | {"Single pass completed"}):
                records = []
                single = name == "Single pass completed"
                for i,r in enumerate(test):
                    t = target(r)
                    if single and t["Pass attempt"] != 1:
                        continue
                    pred = None
                    if i in scores:
                        s = scores[i]
                        if single and "Play" in s and "Incomplete Play" in s:
                            pred = int(s["Play"] > s["Incomplete Play"])
                        elif name in s:
                            pred = int(s[name] >= .5)
                    records.append(dict(label=int(t["Play" if single else name] > 0),
                                        prediction=pred, route=mode))
                result = metrics(records)
                result.pop("routes")
                summaries.append(dict(mode=mode, task=name, train_windows=len(fit),
                                      train_positive=sum(target(r)[name] > 0 for r in fit)
                                      if not single else None, **result, **timing))
    with (out/"scores.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
