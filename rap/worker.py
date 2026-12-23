"""One local model per Slurm job, separated from the hosted API runner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from .__main__ import dump
from .core import load
from .lumi import replay
from .media import frame_input
from .models import GENERATORS, MODELS, generator, embedder
from .stages import tracker, transcriber


def asset(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("media must be inside input directory")
    return path


def process(args, infer):
    raw = args.input.read_bytes()
    root = (args.media_root or args.input.parent).resolve()
    rows = [json.loads(line) for line in raw.splitlines()]
    name = args.model
    digest = hashlib.sha256(raw)
    if any(r["task"] != "contact" for r in rows):
        raise ValueError("only contact is supported")
    stage = name in {"whisper", "tracks"}
    output = args.out / ("tracks.jsonl" if name == "tracks" else
                         "transcribed.jsonl" if stage else "signals.jsonl")
    count = missing = 0
    started = time.monotonic()
    if name == "tracks":
        rows = sorted((r for r in rows if r["kind"] == "frame"),
                      key=lambda r: (r["game"], r["time_ms"]))
    with output.open("x") as fp:
        for r in rows:
            kind = r["kind"]
            if kind == "audio":
                if name != "whisper":
                    raise ValueError("run whisper before scoring")
                file = asset(root, r["file"])
                digest.update(hashlib.sha256(file.read_bytes()).digest())
                text = infer(file)
                count += 1
                if not text:
                    missing += 1
                    continue
                r = dict(r, kind="transcript", text=text)
                del r["file"]
            elif name == "whisper":
                if kind == "frame":
                    # Paths stay relative to the original media root.
                    asset(root, r["file"])
            elif kind in ("transcript", "frame"):
                frame = kind == "frame"
                if (frame and name == "minilm") or (not frame and name in GENERATORS):
                    continue
                meta = {k:r[k] for k in ("source","game","task","time_ms","available_ms","quality")}
                if frame:
                    file = asset(root, r["file"])
                    digest.update(hashlib.sha256(file.read_bytes()).digest())
                    if name.startswith("private-"):
                        p = infer({"frame": frame_input(root, r["file"])})
                    else:
                        from PIL import Image
                        with Image.open(file) as im:
                            image = im.convert("RGB")
                        if name == "tracks":
                            boxes = infer(r["game"], image)
                            print(dump(dict(meta, kind="tracks", people=boxes)), file=fp)
                            count += 1
                            continue
                        p = infer(image if name in GENERATORS else {"image": image})
                else:
                    p = infer({"text": r["text"]})
                count += 1
                if p is None:
                    missing += 1
                    continue
                r = dict(meta, kind="signal", channel="video" if frame else "commentary", score=p)
            print(dump(r), file=fp)
    if not count:
        raise ValueError("no matching inputs for this model")
    if not stage:
        load(output.read_bytes())
    metadata = dict(model=MODELS[name], inputs=count, missing=missing,
                    elapsed_seconds=time.monotonic()-started, input_sha256=digest.hexdigest(),
                    output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    job=os.environ.get("SLURM_JOB_ID"))
    (args.out/"stage.json").write_text(dump(metadata))
    if not stage:
        replay(args.out, output, args.forest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--api", choices=["cohere","vllm"], default="cohere")
    parser.add_argument("--reviewed-code", action="store_true")
    parser.add_argument("--forest", action="store_true")
    args = parser.parse_args()
    name = args.model
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("use lumi.slurm")
    if name.startswith("private-"):
        if not args.port or not 1 <= args.port <= 65535:
            parser.error("supply --port for an authorized loopback server")
    elif not args.weights or not args.weights.exists():
        parser.error("supply an offline snapshot directory or YOLO checkpoint")
    import torch
    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("requires one visible AMD GCD")
    args.out.mkdir(parents=True, exist_ok=False)
    if name in GENERATORS:
        infer = generator(name, args.weights, args.reviewed_code)
    elif name == "whisper":
        infer = transcriber(args.weights)
    elif name == "tracks":
        infer = tracker(args.weights)
    else:
        infer = embedder(name, args.weights, args.port, args.api)
    with torch.inference_mode():
        process(args, infer)


if __name__ == "__main__":
    main()
