"""LUMI-only synthetic pilot; hosted backends never receive external files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time
from urllib.request import Request, urlopen

from .__main__ import demo, dump, run

LOCAL = "sentence-transformers/all-MiniLM-L6-v2"
HOSTED = ("embed-v5.0-pro", "embed-v5.0-fast")
PROMPTS = (
    "Two players collide and make physical contact.",
    "The players pass each other without touching.",
    "A hard hit sends him down.",
    "They bump shoulders on that play.",
    "He slips past untouched.",
    "They keep their distance.",
    "The play moves upfield.",
)


def cloud(model, path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Use an owner-only secret file (chmod 600)")
    key = path.read_text().strip()
    if not key:
        raise ValueError("empty key")
    body = dict(model=model, texts=PROMPTS, input_type="search_document",
                embedding_types=["float"], output_dimension=1024)
    req = Request("https://api.cohere.com/v2/embed", data=dump(body).encode(),
                  headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urlopen(req, timeout=45) as response:
        data = json.load(response)
    return data["embeddings"]["float"], data.get("meta", {}).get("billed_units")


def scores(vectors):
    if len(vectors) != len(PROMPTS) or len(set(map(len, vectors))) != 1:
        raise ValueError("unexpected embedding shape")
    def normalize(v):
        norm = math.hypot(*v)
        if not norm or not math.isfinite(norm):
            raise ValueError("invalid embedding")
        return [x/norm for x in v]
    positive, negative, *rest = map(normalize, vectors)
    return [1/(1+math.exp(-10*sum(x*(a-b) for x,a,b in zip(v,positive,negative))))
            for v in rest]


def cue(row):
    p = row["score"]
    if 0.4 <= p <= 0.6:
        return 4
    return (0 if p > 0.6 else 2) + (row["time_ms"] // 1000) % 2


def benchmark(root, model, encode, rows, device):
    folder = root/model.split("/")[-1]
    folder.mkdir()
    start = time.monotonic()
    embeddings, units = encode()
    elapsed = time.monotonic()-start
    values = scores(embeddings)
    evidence = folder/"signals.jsonl"
    with evidence.open("x") as fp:
        for row in rows:
            if row.get("channel") == "commentary":
                row = dict(row, score=values[cue(row)])
            print(dump(row), file=fp)
    metadata = dict(model=model, device=device, encoding_seconds=elapsed, billed_units=units,
                    prompts=PROMPTS, vectors=embeddings, scores=values,
                    fixture_sha256=hashlib.sha256((root/"fixture.jsonl").read_bytes()).hexdigest())
    (folder/"embedding.json").write_text(dump(metadata))
    for case in ("video", "tracking", "commentary", "video+tracking", "video+tracking+commentary"):
        run(argparse.Namespace(input=evidence, out=folder/case, targets=case.split("+"),
                               delay_ms=2000, budget_ms=0, seed=42, step=5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--cohere-key-file", type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("submit via lumi.slurm")
    import torch
    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("one visible ROCm GCD required; no CPU fallback")
    from sentence_transformers import SentenceTransformer
    local = SentenceTransformer(os.environ.get("RAP_MINILM", LOCAL), device="cuda:0")
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"fixture.jsonl"
    demo(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = []
        if args.cohere_key_file:
            for model in HOSTED:
                futures.append(pool.submit(benchmark, args.out, model,
                                           lambda m=model: cloud(m, args.cohere_key_file),
                                           rows, "Cohere API"))
        benchmark(args.out, LOCAL, lambda: (local.encode(list(PROMPTS)).tolist(), None),
                  rows, torch.cuda.get_device_name(0))
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
