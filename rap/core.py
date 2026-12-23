"""One binary task per replay. No label enters inference."""
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass

CHANNELS = ("video", "tracking", "commentary")
POLICIES = (*CHANNELS, "mean", "adaptive")
FAULTS = ("drop", "delay", "invert", "degrade")


@dataclass(frozen=True)
class Signal:
    channel: str
    time_ms: int
    available_ms: int
    score: float
    quality: float


def unit(x):
    return type(x) in (float, int) and 0 <= x <= 1


def load(raw, evaluation_split="test"):
    windows, streams = {}, defaultdict(list)
    sources, tasks, splits, seen = set(), set(), {}, set()
    for i, line in enumerate(raw.splitlines(), 1):
        r = json.loads(line)
        game, task, kind = r["game"], r["task"], r["kind"]
        if not all(isinstance(x, str) and x.strip() for x in (game, task)):
            raise ValueError(f"invalid identifiers at line {i}")
        tasks.add(task)
        if kind == "window":
            start, end, label = r["start_ms"], r["end_ms"], r["label"]
            split = r["split"]
            if not (type(start) is type(end) is int and 0 <= start < end
                    and type(label) is int and label in (0, 1)
                    and split in ("train", "valid", "test")):
                raise ValueError(f"invalid window at line {i}")
            if splits.setdefault(game, split) != split:
                raise ValueError("game crosses splits")
            key = (game, start, end)
            if key in windows:
                raise ValueError("duplicate window")
            windows[key] = (split, label)
        elif kind == "signal":
            s = Signal(**{k: r[k] for k in Signal.__annotations__})
            if not (s.channel in CHANNELS and unit(s.score) and unit(s.quality)
                    and type(s.time_ms) is type(s.available_ms) is int
                    and 0 <= s.time_ms <= s.available_ms):
                raise ValueError(f"invalid signal at line {i}")
            key = (game, s.channel, s.time_ms)
            if key in seen:
                raise ValueError("duplicate channel timestamp")
            seen.add(key)
            streams[game].append(s)
        else:
            raise ValueError(f"unknown record at line {i}")
        sources.add(r["source"])
    if len(tasks) != 1 or len(sources) != 1 or not sources <= {"fixture", "observed"}:
        raise ValueError("require one task and one source type per file")
    if streams.keys() - splits.keys():
        raise ValueError("signal without corresponding game")
    previous = {}
    rows = []
    for (game, start, end), (split, label) in sorted(windows.items()):
        if start < previous.get(game, 0):
            raise ValueError("overlapping evaluation windows")
        previous[game] = end
        if split == evaluation_split:
            rows.append((game, start, end, label))
    if not rows:
        raise ValueError(f"no {evaluation_split} windows")
    for signals in streams.values():
        signals.sort(key=lambda s: s.time_ms)
    return sources.pop(), tasks.pop(), rows, streams


def fraction(seed, game, start):
    key = json.dumps([seed, game, start]).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64


def align(signals, deadline, targets=(), fault="drop", delay=2000):
    # Input is the slice for one window; take the newest on-time signal.
    evidence = {}
    for s in signals:
        hit = s.channel in targets
        lag = delay if hit and fault == "delay" else 0
        if s.available_ms + lag > deadline or (hit and fault == "drop"):
            continue
        p, q = s.score, s.quality
        if hit and fault == "invert":
            p = 1 - p  # silent contradiction; no quality hint
        if hit and fault == "degrade":
            p, q = 0.5 + 0.2 * (p - 0.5), q * 0.2
        evidence[s.channel] = (p, q)
    return evidence


def predict(policy, evidence):
    if policy in CHANNELS:
        return (evidence[policy][0], policy) if policy in evidence else (None, "missing")
    if not evidence:
        return None, "missing"
    if policy == "mean":
        return sum(p for p, _ in evidence.values()) / len(evidence), "all"
    if policy != "adaptive":
        raise ValueError(policy)
    # Prefer a confident local decision; consult transcript only if uncertain.
    for channels, route in [(CHANNELS[:2], "local"), (CHANNELS, "fusion")]:
        pairs = [evidence[c] for c in channels if c in evidence and evidence[c][1] >= 0.4]
        if not pairs:
            continue
        p = sum(p*q for p, q in pairs) / sum(q for _, q in pairs)
        if abs(p - 0.5) >= 0.20:
            return p, route
    return None, "uncertain"


def metrics(records):
    from collections import Counter
    counts = Counter()
    routes = Counter()
    for r in records:
        y, pred = r["label"], r["prediction"]
        routes[r["route"]] += 1
        if pred is None:
            counts["abstain_pos" if y else "abstain_neg"] += 1
        else:
            counts[{(1,1): "tp", (0,0): "tn", (0,1): "fp", (1,0): "fn"}[y,pred]] += 1
    tp, tn, fp, fn, ap, an = (counts[k] for k in "tp tn fp fn abstain_pos abstain_neg".split())
    n = len(records)
    decided = n - ap - an
    def ratio(a, b):
        return a/b if b else None
    return dict(n=n, tp=tp, tn=tn, fp=fp, fn=fn, abstain_pos=ap, abstain_neg=an,
                coverage=ratio(decided, n), selective_accuracy=ratio(tp+tn, decided),
                accuracy_including_abstentions=ratio(tp+tn, n),
                specificity=ratio(tn, tn+fp+an),
                balanced_accuracy=((tp/(tp+fn+ap)+tn/(tn+fp+an))/2
                                   if tp+fn+ap and tn+fp+an else None),
                correct_fraction=ratio(tp+tn, n), precision=ratio(tp, tp+fp),
                recall=ratio(tp, tp+fn+ap), f1=ratio(2*tp, 2*tp+fp+fn+ap),
                routes=dict(routes))
