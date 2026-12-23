"""Shared Rerank client and optional commentary-only benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.request import Request, build_opener

from .__main__ import dump
from .core import load, unit
from .lumi import PROMPTS, read_key, replay
from .measure import latency
from .media import text_input
from .models import NoRedirect

MODELS = {"fast": "rerank-v5.0-fast", "pro": "rerank-v5.0-pro"}


def rank(model, key, text):
    result = rank_documents(model, key, text, PROMPTS[:2])
    positive, negative = result.pop("scores")
    return dict(result, positive=positive, negative=negative)


def rank_documents(model, key, text, documents):
    payload = dict(model=model, query=text, documents=documents, top_n=len(documents))
    req = Request("https://api.cohere.com/v2/rerank", data=dump(payload).encode(),
                  headers={"Authorization": "Bearer "+key, "Content-Type": "application/json"})
    start = time.perf_counter_ns()
    with build_opener(NoRedirect()).open(req, timeout=45) as response:
        result = json.load(response)
    elapsed = time.perf_counter_ns() - start
    scores = {}
    for hit in result["results"]:
        idx, value = hit["index"], hit["relevance_score"]
        if type(idx) is not int or idx not in range(len(documents)) or idx in scores or not unit(value):
            raise ValueError("invalid Rerank result")
        scores[idx] = value
    if len(scores) != len(documents):
        raise ValueError("missing Rerank result")
    return dict(scores=[scores[i] for i in range(len(documents))], request_ns=elapsed,
                billed_units=result.get("meta",{}).get("billed_units"))


def prepare(raw):
    rows, texts = [], {}
    for line in raw.splitlines():
        row = json.loads(line)
        if row["kind"] == "frame":
            continue
        if row["kind"] == "transcript":
            text_input(row["text"])
            texts[len(rows)] = row["text"]
            row = {k:row[k] for k in ("game","source","task","quality","time_ms","available_ms")}
            row.update(kind="signal", channel="commentary", score=.5)
        elif row["kind"] == "signal" and row["channel"] == "commentary":
            raise ValueError("remove precomputed commentary for this comparison")
        rows.append(row)
    _, task, windows, _ = load("\n".join(map(dump, rows)).encode())
    if task != "contact":
        raise ValueError("Rerank anchors require contact labels")
    bounds = {}
    for game, start, end, _ in windows:
        bounds.setdefault(game, []).append((start,end))
    eligible = {}
    for i, text in texts.items():
        r = rows[i]
        if any(a <= r["time_ms"] < b and r["available_ms"] <= b
               for a,b in bounds.get(r["game"], [])):
            eligible[i] = text
    if not eligible:
        raise ValueError("no on-time test commentary")
    return {i:r for i,r in enumerate(rows) if r["game"] in bounds and
            (i not in texts or i in eligible)}, eligible


def execute(args):
    if not args.allow_text_upload:
        raise PermissionError("explicit transcript upload approval required")
    raw = args.input.read_bytes()
    rows, texts = prepare(raw)
    models = list(MODELS.values()) if args.tier == "both" else [MODELS[args.tier]]
    unique = list(dict.fromkeys(texts.values()))
    needed = len(unique)*len(models)
    if needed > args.max_calls:
        raise ValueError(f"need {needed} calls; exceeds cap of {args.max_calls}")
    key = read_key(args.cohere_key_file)
    args.out.mkdir(parents=True, exist_ok=False)
    for model in models:
        folder = args.out/model
        folder.mkdir()
        results = {}
        with (folder/"requests.jsonl").open("x") as log:
            for text in unique:
                result = rank(model, key, text)
                results[text] = result
                print(dump(dict(result, query_sha256=hashlib.sha256(text.encode()).hexdigest())),
                      file=log, flush=True)
        path = folder/"signals.jsonl"
        ties = 0
        with path.open("x") as f:
            for i, row in rows.items():
                if i in texts:
                    hit = results[texts[i]]
                    delta = hit["positive"]-hit["negative"]
                    if delta == 0:
                        ties += 1
                        continue
                    row = dict(row, score=.5+.5*delta)
                print(dump(row), file=f)
        meta = dict(model=model, anchors=PROMPTS[:2], calls=len(unique), ties=ties,
                    input_sha256=hashlib.sha256(raw).hexdigest(),
                    **latency(hit["request_ns"] for hit in results.values()))
        (folder/"rerank.json").write_text(dump(meta))
        replay(folder, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--tier", choices=["fast","pro","both"], default="fast")
    parser.add_argument("--cohere-key-file", type=Path, required=True)
    parser.add_argument("--max-calls", type=int, default=20)
    parser.add_argument("--allow-text-upload", action="store_true")
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("submit via hockey.slurm rerank")
    execute(parser.parse_args())
