import argparse
from bisect import bisect_left
import hashlib
import json
from pathlib import Path
import random
import time

from .core import CHANNELS, FAULTS, POLICIES, align, fraction, load, metrics, predict
from .measure import latency


def dump(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))


def demo(path):
    rng = random.Random(41)
    with path.open("x") as out:
        for game in range(4):
            meta = dict(source="fixture", game=f"synthetic-{game}", task="contact")
            for i in range(30):
                t = i * 1000
                y = int(rng.random() < 0.35)
                print(dump(dict(meta, kind="window", start_ms=t, end_ms=t+1000,
                                label=y, split="test")), file=out)
                for channel in CHANNELS:
                    quality = rng.uniform(0.2, 1)
                    p = min(1, max(0, rng.gauss(0.2 + 0.6*y, 0.55-0.4*quality)))
                    lag = rng.randrange(1300) if channel == "commentary" else 50
                    print(dump(dict(meta, kind="signal", channel=channel, time_ms=t+400,
                                    available_ms=t+400+lag, score=p, quality=quality)), file=out)


def run(args):
    started = time.perf_counter()
    raw = args.input.read_bytes()
    source, task, windows, streams = load(raw)
    policies = POLICIES
    if getattr(args, "forest", False):
        from .forest import fit
        router = fit(raw, args.seed, args.budget_ms)
        policies = (*POLICIES, "forest")
    targets = sorted(set(args.targets))
    if args.budget_ms < 0 or args.delay_ms <= 0 or not 1 <= args.step <= 100 or 100 % args.step:
        raise ValueError("nonnegative budget, positive delay and step dividing 100 required")
    dispatch = None
    if getattr(args, "aer", False) and not args.candidate:
        raise ValueError("--aer requires ordered candidates")
    if getattr(args, "candidate", None):
        from .router import Router
        dispatch = Router(raw, args)
        policies = (*policies, "rap")
        if dispatch.aer:
            policies = (*policies, "rap-aer")
    indices = {g: [s.time_ms for s in seq] for g, seq in streams.items()}
    replay = []
    for game, start, end, label in windows:
        times = indices.get(game, [])
        signals = streams.get(game, [])[bisect_left(times,start):bisect_left(times,end)]
        replay.append((game, start, end, label, signals, fraction(args.seed, game, start)))
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(task=task, source=source, input_sha256=hashlib.sha256(raw).hexdigest(),
                    protocol=1, games=len({w[0] for w in windows}), windows=len(windows),
                    targets=targets, seed=args.seed, budget_ms=args.budget_ms,
                    delay_ms=args.delay_ms, step=args.step, policies=policies,
                    code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(Path(__file__).parent.glob("*.py"))})
    if dispatch:
        if dispatch.aer:
            manifest["aer"] = dispatch.aer.report
        manifest.update(cost_order=list(dispatch.candidates), candidate_sha256=dispatch.hashes,
                        oracle_rows=len(dispatch.audit), router="rap-forest-v1")
        with (args.out/"oracle.train.jsonl").open("x") as out:
            for record in dispatch.audit:
                print(dump(record), file=out)
    manifest["timing_scope"] = "policy only; cached decisions included; no upstream inference"
    if task == "zone_entry" and targets == ["tracking"]:
        if dispatch:
            policies = ("tracking", "rap") + (("rap-aer",) if dispatch.aer else ())
        else:
            policies = ("tracking",)
        manifest["policies"] = policies
    rankers = {}
    if getattr(args, "rerank_router", None):
        from .selection import prepare, context
        if not dispatch:
            raise ValueError("--rerank-router requires ordered candidates")
        rankers = prepare(args, task, dispatch.candidates, replay)
        policies = (*policies, *rankers)
        manifest.update(policies=policies, routing="quality-v1; API timing in routing.jsonl")
    manifest["setup_seconds"] = time.perf_counter()-started
    scenarios = [("clean", 0)] + [(f, r) for f in FAULTS for r in range(args.step,101,args.step)]
    summaries = []
    baseline = {}
    with (args.out/"decisions.jsonl").open("x") as log:
        for fault, rate in scenarios:
            buckets = {k: [] for k in policies}
            selected = changed = 0
            for game, start, end, label, signals, u in replay:
                active = u < rate/100
                deadline = end + args.budget_ms
                clean = align(signals, deadline)
                evidence = align(signals, deadline, targets if active else (), fault, args.delay_ms)
                selected += active
                changed += evidence != clean
                for policy in policies:
                    tic = time.perf_counter_ns()
                    attempts = []
                    trace = {} if policy == "rap-aer" else None
                    if policy in ("rap", "rap-aer") or policy in rankers:
                        score, route, attempts = dispatch.dispatch(
                            evidence, (game, start, end), targets if active else (), fault, trace,
                            rankers.get(policy))
                    elif policy == "forest":
                        score, route = router(evidence)
                    else:
                        score, route = predict(policy, evidence)
                    elapsed = time.perf_counter_ns() - tic
                    pred = None if score is None else int(score >= 0.5)
                    key = game, start, policy
                    if not rate:
                        baseline[key] = pred
                    row = dict(game=game, start_ms=start, end_ms=end, label=label, score=score,
                               prediction=pred, route=route, selected=active, changed=evidence!=clean,
                               clean_prediction=baseline[key], attempts=attempts, policy_ns=elapsed)
                    if policy in rankers and attempts:
                        row["routing_context"] = context(evidence)
                    print(dump(dict(row, policy=policy, aer=trace, fault=fault, rate_pct=rate,
                                    signals=evidence, policy_ns=elapsed)), file=log)
                    buckets[policy].append(row)
            for policy, records in buckets.items():
                summaries.append(dict(policy=policy, fault=fault, rate_pct=rate,
                                      selected=selected, changed=changed,
                                      **latency(r["policy_ns"] for r in records),
                                      lost_correct=sum(r["clean_prediction"] == r["label"] != r["prediction"]
                                                       for r in records), **metrics(records)))
    manifest["elapsed_seconds"] = time.perf_counter()-started
    for name, obj in [("summary", summaries), ("manifest", manifest)]:
        (args.out/f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    print(f"{source}: {len(windows)} test windows, {len(summaries)} comparisons in {args.out}")


def main():
    parser = argparse.ArgumentParser(description="Offline event replay")
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("demo")
    fixture.add_argument("path", type=Path)
    bench = commands.add_parser("run")
    bench.add_argument("input", type=Path)
    bench.add_argument("out", type=Path)
    bench.add_argument("--step", type=int, default=5)
    bench.add_argument("--targets", choices=CHANNELS, nargs="+", default=["video"])
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--forest", action="store_true")
    bench.add_argument("--rerank-router", choices=["fast", "pro", "both"])
    bench.add_argument("--allow-routing-upload", action="store_true")
    bench.add_argument("--cohere-key-file", type=Path)
    bench.add_argument("--max-router-calls", type=int, default=20)
    bench.add_argument("--aer", action="store_true")
    bench.add_argument("--aer-shots", type=int, default=384)
    bench.add_argument("--aer-maxiter", type=int, default=60)
    bench.add_argument("--aer-device", choices=["GPU","CPU"], default="GPU")
    bench.add_argument("--candidate", action="append", metavar="NAME=FILE",
                       help="RAP model replay; repeat in increasing cost order")
    bench.add_argument("--budget-ms", type=int, default=0)
    bench.add_argument("--delay-ms", type=int, default=2000)
    args = parser.parse_args()
    if args.command == "demo":
        demo(args.path)
    else:
        run(args)


if __name__ == "__main__":
    main()
