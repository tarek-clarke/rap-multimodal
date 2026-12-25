"""Validate paired VIP-HTD measurements and print pooled detection F1."""
import json
from collections import Counter, defaultdict
from pathlib import Path

methods = ("clean", "hold", "linear")
frames = defaultdict(Counter)
totals = defaultdict(Counter)
for path in sorted(Path("results").glob("vip-118865[56].jsonl")):
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            split, clip, method = row["split"], row["clip"], row["method"]
            frames[split, clip, row["frame"]][method] += 1
            tp, fp, fn = row["counts"]
            for group in (split, "all"):
                totals[group, method].update(tp=tp, fp=fp, fn=fn)

assert len(frames) == 14766 and all(v == Counter(methods) for v in frames.values())
for group in ("test", "validation", "train", "all"):
    cases = [(c, i) for s, c, i in frames if group in (s, "all")]
    print(group, len({c for c, i in cases}), len(cases))
    for method in methods:
        v = totals[group, method]
        print(method, f"{2*v['tp']/(2*v['tp']+v['fp']+v['fn']):.2%}")
