"""Post-ingestion contact evidence. No raw media in reports."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time

from .__main__ import dump
from .core import load
from .lumi import HOSTED, LOCAL, PROMPTS, replay, request_embeddings, scores


def text_input(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        raise ValueError("expected 1-2000 characters of commentary")
    return {"content": [{"type": "text", "text": text}]}


def frame_input(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("expected an in-directory frame up to 1 MB")
    raw = path.read_bytes()
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        fmt = "png"
    elif raw.startswith(b"\xff\xd8\xff"):
        fmt = "jpeg"
    else:
        raise ValueError("expected PNG or JPEG")
    url = f"data:image/{fmt};base64," + base64.b64encode(raw).decode("ascii")
    return {"content": [{"type": "image_url", "image_url": {"url": url}}]}


def prepare(path):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw)
    rows, pending = [], {}
    for line in raw.splitlines():
        r = json.loads(line)
        kind = r["kind"]
        if kind in ("frame", "transcript"):
            video = kind == "frame"
            pending[len(rows)] = r
            r = {k: r[k] for k in ("source", "game", "task", "time_ms", "available_ms", "quality")}
            r.update(kind="signal", channel="video" if video else "commentary", score=0.5)
        rows.append(r)
    _, task, windows, _ = load("\n".join(map(dump, rows)).encode())
    if task != "contact":
        raise ValueError("the current anchor phrases require task=contact")
    games = {w[0] for w in windows}
    rows = {i: row for i, row in enumerate(rows) if row["game"] in games}
    if not 1 <= len(pending.keys() & rows.keys()) <= 256:
        raise ValueError("pilot requires 1-256 test frames/transcripts")
    items = {}
    for i, r in pending.items():
        if i not in rows:
            continue
        item = (frame_input(path.resolve().parent, r["file"]) if r["kind"] == "frame"
                else text_input(r["text"]))
        digest.update(hashlib.sha256(dump(item).encode()).digest())
        items[i] = item
    return rows, items, digest.hexdigest()


def hosted(model, key, items):
    usage = []
    def embed(batch, role):
        vectors, units = request_embeddings(model, key, dict(inputs=batch, input_type=role))
        if len(vectors) != len(batch) or any(len(v) != 1024 for v in vectors):
            raise ValueError("invalid Embed 5 response shape")
        usage.append(units)
        return vectors

    start = time.monotonic()
    anchors = embed([text_input(t) for t in PROMPTS[:2]], "search_document")
    vectors = []
    for i in range(0, len(items), 4):
        vectors.extend(embed(items[i:i+4], "search_query"))
    return anchors, vectors, usage, time.monotonic()-start


def compare(root, path, local, key=None, consent=False):
    if key and not consent:
        raise PermissionError("explicit media upload consent required")
    rows, items, digest = prepare(path)
    text_ids = [i for i in items if rows[i]["channel"] == "commentary"]
    if not text_ids:
        raise ValueError("include test transcripts for the MiniLM comparison")

    def save(name, ids, anchors, vectors, **metadata):
        folder = root/name
        folder.mkdir()
        values = dict(zip(ids, scores(anchors+vectors, len(ids)+2), strict=True))
        evidence = folder/"signals.jsonl"
        with evidence.open("x") as fp:
            for i, row in rows.items():
                if i in items:
                    if i not in values:
                        continue
                    row = dict(row, score=values[i])
                print(dump(row), file=fp)
        (folder/"embedding.json").write_text(dump(dict(
            metadata, input_sha256=digest, anchors=PROMPTS[:2], n=len(ids))))
        replay(folder, evidence)

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {m: pool.submit(hosted, m, key, list(items.values())) for m in HOSTED} if key else {}
        start = time.monotonic()
        vec = local.encode([*PROMPTS[:2], *(items[i]["content"][0]["text"] for i in text_ids)]).tolist()
        save("minilm-text", text_ids, vec[:2], vec[2:], model=LOCAL,
             encoding_seconds=time.monotonic()-start)
        results = {m: f.result() for m, f in tasks.items()}
    for model, (anchors, vectors, usage, elapsed) in results.items():
        by_id = dict(zip(items, vectors, strict=True))
        save(model+"-text", text_ids, anchors, [by_id[i] for i in text_ids],
             model=model, reused_from=model)
        save(model, items, anchors, vectors, model=model, billed_units=usage,
             encoding_seconds=elapsed)
    if results:
        pro, fast = HOSTED
        save("pro-index-fast-query", items, results[pro][0], results[fast][1],
             index_model=pro, query_model=fast, reused_from=list(HOSTED))
