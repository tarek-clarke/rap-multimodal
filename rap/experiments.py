"""One independently reproducible experiment cell per job."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256, file_digest
import json
import math
from pathlib import Path
import time

from .core import fraction
from .measure import latency


def hidden(args, group, frame):
    block = frame // args.block if args.fault == "burst" else frame
    return fraction(args.seed, group, block) < args.rate/100


def stathletes(a):
    from .hockey import freeze
    from .game_events import evaluate
    def mask(game, period, image):
        return hidden(a, (game, period), int(image.rsplit("_",1)[1]))
    frozen = a.out/"frozen"
    freeze(a.root, frozen, mask)
    evaluate(frozen, a.out/"events")
    return {"scope":"held-out regulation event reconstruction; see events/scores.csv"}


def recover(positions, missing, method, gap):
    history = []
    for frame, point in sorted(positions.items()):
        if not missing(frame):
            history = (history + [(frame,point)])[-2:]
            continue
        pred = None
        if history and frame-history[-1][0] <= gap:
            t, pred = history[-1]
            if method == "velocity" and len(history)==2:
                u, prev = history[0]
                if t-u <= gap:
                    pred = tuple(b+(b-a)*(frame-t)/(t-u) for a,b in zip(prev,pred))
        yield frame, point, pred


def mcgill(a):
    clips = sorted((a.root/"MOT_Challenge_Sytle_Label/test").glob("*/gt.txt"))
    if not clips:
        raise ValueError("missing McGill test gt.txt")
    results = []
    for path in clips:
        tracks = defaultdict(dict)
        with path.open(encoding="utf-8-sig") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                frame, player = map(int,row[:2])
                x,y,w,h = map(float,row[2:6])
                if frame in tracks[player] or not all(map(math.isfinite,(x,y,w,h))) or min(w,h)<=0:
                    raise ValueError(f"invalid MOT box in {path} at {frame}/{player}")
                tracks[player][frame] = (x+w/2,y+h/2)
        clip = path.parent.name
        for method in ("hold","velocity"):
            start = time.perf_counter_ns()
            errors = []
            masked = 0
            for points in tracks.values():
                for _,point,pred in recover(points,lambda t:hidden(a,clip,t),method,a.gap):
                    masked += 1
                    if pred is not None:
                        errors.append(math.dist(point,pred))
            results.append(dict(clip=clip, method=method, masked_boxes=masked,
                recovered=len(errors), coverage=len(errors)/masked if masked else None,
                rmse_px=math.sqrt(sum(e*e for e in errors)/len(errors)) if errors else None,
                replay_ns=time.perf_counter_ns()-start))
    return results


def iou(a,b):
    x,y,w,h = a
    u,v,s,t = b
    inter = max(0,min(x+w/2,u+s/2)-max(x-w/2,u-s/2))*max(0,min(y+h/2,v+t/2)-max(y-h/2,v-t/2))
    return inter/(w*h+s*t-inter)


def match(truth, predictions, counts):
    remaining = list(truth)
    for cls,conf,box in sorted(predictions,key=lambda p:-p[1]):
        best = max(((iou(box,b),i) for i,(c,b) in enumerate(remaining) if c==cls),default=(0,None))
        if best[0] >= .5:
            remaining.pop(best[1])
            counts[cls][0] += 1
        else:
            counts[cls][1] += 1
    for cls,_ in remaining:
        counts[cls][2] += 1


def hockeyai(a):
    from PIL import Image
    from ultralytics import YOLO
    if not a.weights or not a.weights.is_file():
        raise ValueError("supply a local trained HockeyAI checkpoint")
    model = YOLO(str(a.weights.resolve()))
    classes = json.loads((a.root/"classes.json").read_text())
    if len(classes)!=7 or model.names != dict(enumerate(classes)):
        raise ValueError("checkpoint must match seven annotation classes in ID order")
    ids = (a.root/"test.txt").read_text().splitlines()
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("need unique held-out image stems")
    times, counts = [], defaultdict(lambda:[0,0,0])
    for stem in sorted(ids):
        if not stem or Path(stem).name != stem:
            raise ValueError("invalid image ID")
        truth = []
        for line in (a.root/"annotations"/(stem+".txt")).read_text().splitlines():
            cls,*values = line.split()
            box = tuple(map(float,values))
            if int(cls) not in model.names or len(box)!=4 or not all(0<=v<=1 for v in box) or min(box[2:])<=0:
                raise ValueError("invalid YOLO annotation")
            truth.append((int(cls),box))
        with Image.open(a.root/"frames"/(stem+".jpg")) as im:
            image = im.convert("RGB")
        width,height = image.size
        for x in range(0,width,32):
            for y in range(0,height,32):
                if hidden(a,stem,(x,y)):
                    image.paste((0,0,0),(x,y,min(width,x+32),min(height,y+32)))
        start = time.perf_counter_ns()
        boxes = model.predict(image,device=0,conf=.25,verbose=False)[0].boxes.cpu()
        preds = list(zip(map(int,boxes.cls.tolist()),boxes.conf.tolist(),boxes.xywhn.tolist()))
        times.append(time.perf_counter_ns()-start)
        match(truth,preds,counts)
    scores = {}
    for i,name in enumerate(classes):
        tp,fp,fn = counts[i]
        scores[name] = dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None)
    return dict(images=len(ids), classes=scores, **latency(times))


def tempuckey(a):
    from .tempuckey import windows, evaluate
    return evaluate(list(windows(a, hidden)))


RUN = dict(e1=stathletes,e2=mcgill,e3=hockeyai,e4=tempuckey)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("study",choices=RUN)
    p.add_argument("root",type=Path)
    p.add_argument("--cell",type=int,default=0,choices=range(210),metavar="0..209")
    p.add_argument("--fault",choices=("drop","burst","patch"))
    p.add_argument("--target",choices=("video","text","both"),default="both")
    p.add_argument("--weights",type=Path)
    p.add_argument("--gap",type=int,default=30)
    p.add_argument("--block",type=int,default=15)
    a = p.parse_args()
    a.seed,a.rate = 42+a.cell//21,5*(a.cell%21)
    a.fault = a.fault or ("patch" if a.study=="e3" else "drop")
    if (a.study=="e3") != (a.fault=="patch") or min(a.gap,a.block)<1:
        p.error("patch only for e3; use positive block and gap")
    if a.study!="e4" and a.target!="both" or a.study=="e4" and a.fault=="burst" and a.target!="video":
        p.error("target only for e4; burst requires --target video")
    if not a.root.is_dir() or a.out.resolve().is_relative_to(a.root.resolve()):
        p.error("stage input directory and use a separate output path")
    a.out.mkdir(parents=True,exist_ok=False)
    inputs = [a.root/"manifest.json"] if a.study=="e1" else sorted(
        f for f in a.root.rglob("*") if f.is_file() and ".git" not in f.parts)
    if a.weights:
        inputs.append(a.weights)
    hashes = {}
    for path in inputs:
        with path.open("rb") as f:
            hashes[str(path)] = file_digest(f,"sha256").hexdigest()
    manifest = dict(config=vars(a),inputs=hashes,
                    code={f.name:sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob("*.py")})
    (a.out/"manifest.json").write_text(json.dumps(manifest,default=str,indent=2))
    start = time.perf_counter()
    results = RUN[a.study](a)
    (a.out/"results.json").write_text(json.dumps(dict(results=results,
        seconds=time.perf_counter()-start),allow_nan=False,indent=2))


if __name__=="__main__":
    main()
