"""Retrospective one-second clip windows; no filename features."""
import csv
import json
import math
from collections import defaultdict
from time import perf_counter_ns

from .core import metrics, predict
from .measure import latency


def annotations(root):
    source = root/"annotations/tempuckey_annotations_splits.csv"
    events = defaultdict(list)
    with source.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            start,end = int(row["beg_frame"]), int(row["end_frame"])
            if row["action"] not in ("faceoff","tripping") or not 0 <= start < end:
                raise ValueError("invalid action interval")
            events[row["video"]].append((start,end,row["action"]))
    games, videos = {}, {}
    with (root/"games.csv").open() as f:
        for r in csv.DictReader(f):
            game,video,split = r["game"],r["video"],r["split"]
            if not game.strip() or split not in ("test","train") or games.setdefault(game,split)!=split:
                raise ValueError("invalid split or game leakage")
            if video in videos or video not in events or "/" in video or not video.endswith(".mp4"):
                raise ValueError("duplicate or unknown clip")
            if not (root/"videos"/video).is_file():
                raise ValueError(f"stage authorized clip: {video}")
            videos[video] = game,split
    if set(games.values()) != {"train","test"}:
        raise ValueError("need separate training and test games")
    captions = defaultdict(list)
    with (root/"subtitles.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["video"] in videos:
                if not 0<=r["start_ms"]<r["end_ms"] or not r["text"].strip():
                    raise ValueError("invalid subtitle")
                captions[r["video"]].append(r)
    if set(captions)!=set(videos):
        raise ValueError("missing synchronized subtitles")
    return events,videos,captions


def windows(a, hidden):
    import cv2
    import numpy as np
    events,videos,captions = annotations(a.root)
    for video,(game,split) in sorted(videos.items()):
        cap = cv2.VideoCapture(str(a.root/"videos"/video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps<1:
            raise ValueError("unreadable clip")
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame = 0
        try:
            while frame < expected:
                first = frame
                stop = min(expected, round((round(first/fps)+1)*fps))
                imgs = []
                while frame < stop:
                    ok,img = cap.read()
                    if not ok:
                        raise ValueError(f"truncated clip {video}")
                    if not (split=="test" and a.target!="text" and hidden(a,video,frame)):
                        imgs.append(cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(16,9)).astype(float)/255)
                    frame += 1
                text = " ".join(c["text"] for i,c in enumerate(captions[video])
                    if c["start_ms"] < stop*1000/fps and c["end_ms"] > first*1000/fps
                    and not (split=="test" and a.target!="video" and hidden(a,("text",video),i)))
                features = np.concatenate([np.mean(imgs,axis=0),np.std(imgs,axis=0)]).ravel() if imgs else None
                labels = {action for start,end,action in events[video] if start<stop and end>first}
                yield dict(game=game,split=split,video=features,commentary=text or None,
                           quality=len(imgs)/(stop-first), labels=labels)
            if expected < max(end for _,end,_ in events[video]):
                raise ValueError("clip shorter than annotations")
        finally:
            cap.release()


def evaluate(rows):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    train,test = ([r for r in rows if r["split"]==s] for s in ("train","test"))
    result = []
    for action in ("faceoff","tripping"):
        signals = [{} for _ in test]
        timings = {}
        for channel in ("video","commentary"):
            fit = [r for r in train if r[channel] is not None]
            y = [int(action in r["labels"]) for r in fit]
            if len(set(y))<2:
                raise ValueError(f"need positive and negative train windows for {channel}/{action}")
            clf = LogisticRegression(max_iter=1000,class_weight="balanced")
            if channel=="commentary":
                clf = make_pipeline(TfidfVectorizer(ngram_range=(1,2)),clf)
            clf.fit([r[channel] for r in fit],y)
            ids = [i for i,r in enumerate(test) if r[channel] is not None]
            start = perf_counter_ns()
            if ids:
                probs = clf.predict_proba([test[i][channel] for i in ids])
                for i,p in zip(ids,probs):
                    signals[i][channel] = (float(p[1]),test[i]["quality"] if channel=="video" else 1.)
            timings[channel] = perf_counter_ns()-start if ids else None
        for policy in ("video","commentary","mean","adaptive"):
            records,times = [],[]
            for r,e in zip(test,signals):
                start = perf_counter_ns()
                p,route = predict(policy,e)
                times.append(perf_counter_ns()-start)
                records.append(dict(label=int(action in r["labels"]),route=route,
                                    prediction=None if p is None else int(p>=.5)))
            result.append(dict(action=action,policy=policy,shared_batch_ns=timings,
                               **metrics(records),**latency(times)))
    return result
