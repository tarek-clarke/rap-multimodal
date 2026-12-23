"""Known-ID causal routing pilot. Fit expected squared loss difference on training clips."""
from collections import defaultdict, Counter
import csv, json, os
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from rap.core import fraction

root = Path("mcgill/MOT_Challenge_Sytle_Label")
out = Path("route-"+os.environ["SLURM_JOB_ID"])
out.mkdir()

def load(split):
    for path in sorted((root/split).glob("*/gt.txt")):
        tracks = defaultdict(dict)
        with path.open(encoding="utf-8-sig") as fp:
            for row in csv.reader(fp):
                if not row:
                    continue
                t, p = map(int,row[:2])
                x,y,w,h = map(float,row[2:6])
                tracks[p][t] = None if t in tracks[p] else (x+w/2,y+h/2)
        yield path.parent.name, [sorted((t,v) for t,v in track.items() if v is not None)
                                 for track in tracks.values()]

def examples(clip, tracks, seed, rate, block):
    mask = {}
    rows = []
    missed = 0
    for track in tracks:
        history = []
        for t,(x,y) in track:
            if t not in mask:
                mask[t] = fraction(seed,clip,t//block)<rate/100
            if not mask[t]:
                history = history[-1:]+[(t,x,y)]
                continue
            if not history or t-history[-1][0]>30:
                missed+=1
                continue
            s,a,b = history[-1]
            gap=t-s
            dt,vx,vy=0,0,0
            if len(history)==2 and s-history[0][0]<=30:
                u,c,d=history[0]
                dt=s-u
                vx,vy=(a-c)/dt,(b-d)/dt
            rows.append((gap,dt,abs(vx),abs(vy),vx*vx+vy*vy,
                         (x-a)**2+(y-b)**2,(x-a-gap*vx)**2+(y-b-gap*vy)**2))
    return np.asarray(rows),missed

conditions=[(rate,block) for rate in (20,50,80) for block in (1,15)]
rng=np.random.default_rng(42)
parts=[]
wins=Counter()
for clip,tracks in load("train"):
    for rate,block in conditions:
        z,_=examples(clip,tracks,42,rate,block)
        wins.update(np.sign(z[:,-2]-z[:,-1]).astype(int).tolist())
        parts.append(z[rng.choice(len(z),min(3000,len(z)),replace=False)])
assert wins[-1] and wins[1]
z=np.vstack(parts)
model=DecisionTreeRegressor(max_depth=6,min_samples_leaf=500,random_state=42)
model.fit(z[:,:5],z[:,5]-z[:,6])
print("train hold/tie/velocity",wins,flush=True)
results=[]
for clip,tracks in load("test"):
    for rate,block in conditions:
        for seed in range(42,48):
            z,missed=examples(clip,tracks,seed,rate,block)
            h,v=z[:,5],z[:,6]
            select=model.predict(z[:,:5])>0
            results.append(dict(clip=clip,rate=rate,block=block,seed=seed,n=len(z),
                missed=missed,velocity_selected=int(select.sum()),hold=h.sum(),
                velocity=v.sum(),router=np.where(select,v,h).sum(),oracle=np.minimum(h,v).sum()))
(out/"results.json").write_text(json.dumps(dict(wins=dict(wins),results=results),allow_nan=False))
