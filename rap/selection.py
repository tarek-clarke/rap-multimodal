"""Zero-shot model routing over frozen candidates, independent of the oracle."""
import json

from .core import CHANNELS, FAULTS, align
from .lumi import read_key
from .rerank import MODELS, rank_documents
from .router import gate

PROFILES = {
    "zone_entry": {
        "near": "Tracking proximity to the line. Works with sparse positions but cannot establish direction.",
        "crossing": "Directional line crossing from consecutive tracking positions. Requires a valid pair.",
        "sustained": "Directional crossing with continued presence beyond the line. Needs dense tracking.",
    },
}


def context(e):
    def quality(channel):
        if channel not in e:
            return "missing"
        q = e[channel][1]
        return "high" if q >= .8 else "medium" if q >= .4 else "low"
    return ", ".join(f"{c}: {quality(c)}" for c in CHANNELS)


def prepare(args, task, candidates, replay):
    if not args.allow_routing_upload or not args.cohere_key_file:
        raise ValueError("require --allow-routing-upload and --cohere-key-file")
    profiles = PROFILES.get(task, {})
    if not candidates or set(candidates) - profiles.keys():
        raise ValueError(f"require --candidate names from {sorted(profiles)}")
    documents = [f"Cost rank {i}: {profiles[name]}" for i, name in enumerate(candidates, 1)]
    contexts = set()
    for _, _, end, _, signals, _ in replay:
        for fault in ("clean", *FAULTS):
            e = align(signals, end + args.budget_ms, () if fault == "clean" else args.targets,
                      fault, args.delay_ms)
            if gate(e) is None:
                contexts.add(context(e))
    tiers = list(MODELS) if args.rerank_router == "both" else [args.rerank_router]
    count = len(contexts) * len(tiers)
    if count > args.max_router_calls:
        raise ValueError(f"{count} required requests exceed --max-router-calls")
    key = read_key(args.cohere_key_file)
    tables = {}
    with (args.out/"routing.jsonl").open("x") as log:
        for tier in tiers:
            policy = "rap-rerank-" + tier
            tables[policy] = {}
            for state in sorted(contexts):
                query = (f"Detect hockey {task.replace('_', ' ')}. Signal quality: {state}. "
                         "Prefer the most suitable evidence, then lower cost rank.")
                result = rank_documents(MODELS[tier], key, query, documents)
                scores = dict(zip(candidates, result.pop("scores"), strict=True))
                order = sorted(candidates, key=scores.get, reverse=True)
                tables[policy][state] = order
                print(json.dumps(dict(policy=policy, model=MODELS[tier], context=state,
                                      query=query, documents=documents, scores=scores,
                                      order=order, **result)), file=log, flush=True)
    return {policy: (lambda e, table=table: table[context(e)]) for policy, table in tables.items()}
