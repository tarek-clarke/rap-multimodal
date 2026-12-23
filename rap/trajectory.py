"""Causal 60 Hz puck recovery. Hide the whole current observation, including velocity."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter_ns

from .core import fraction
from .measure import latency


def valid(point):
    return (isinstance(point, list) and len(point)==3 and
            all(type(v) in (int,float) and math.isfinite(v) for v in point))


def evaluate(rows, rate, method, seed):
    last = {}
    errors, times = [], []
    hidden = known = 0
    for r in rows:
        shot, frame = r["shot"], r["frame"]
        if not valid(r["puck"]):
            continue
        known += 1
        if fraction(seed, shot, frame) >= rate/100:
            last[shot] = r
            continue
        hidden += 1
        start = perf_counter_ns()
        previous = last.get(shot)
        if previous is None:
            continue
        dt = frame-previous["frame"]
        if dt <= 0:
            raise ValueError("non-monotone frame number")
        if dt > 30:
            continue
        pred = previous["puck"]
        if method == "velocity":
            if not valid(previous["velocity"]):
                continue
            pred = [a+v*dt/60 for a,v in zip(pred,previous["velocity"])]
        times.append(perf_counter_ns()-start)
        errors.append(math.dist(pred,r["puck"])*.3048)
    n = len(errors)
    return dict(method=method, rate_pct=rate, known=known, hidden=hidden, recovered=n,
                coverage=n/hidden if hidden else None,
                mean_error_m=sum(errors)/n if n else None,
                rmse_m=math.sqrt(sum(e*e for e in errors)/n) if n else None,
                **latency(times))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,default=42)
    args = p.parse_args()
    raw = args.input.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    rows.sort(key=lambda r:(r["shot"],r["frame"]))
    if len({(r["shot"],r["frame"]) for r in rows}) != len(rows):
        raise ValueError("duplicate frame")
    report = dict(input_sha256=hashlib.sha256(raw).hexdigest(), seed=args.seed,
                  timing="successful recovery operations only",
                  results=[evaluate(rows,r,m,args.seed) for r in range(5,101,5)
                           for m in ("hold","velocity")])
    with args.out.open("x") as f:
        json.dump(report,f,indent=2)


if __name__ == "__main__":
    main()
