"""In-dataset sensitivity only. No verified holdout."""
import os, time, random, zipfile, json
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import cv2, numpy as np, torch
from ultralytics import YOLO
from ultralytics.nn import modules as m
from ultralytics.nn.tasks import DetectionModel
from rap.experiments import match

n = torch.nn
torch.serialization.add_safe_globals([n.Conv2d,n.BatchNorm2d,n.MaxPool2d,n.SiLU,
    n.ModuleList,n.Sequential,n.Upsample,m.C2f,m.Detect,m.Bottleneck,m.DFL,
    m.SPPF,m.Concat,m.Conv,DetectionModel])
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]="1"
model=YOLO("hockey.pt")
print(model.names,flush=True)
z=zipfile.ZipFile("hockey.zip")
ids=sorted(p.split("/")[-1][:-4] for p in z.namelist() if p.startswith("SHL/frames/") and p.endswith(".jpg"))
assert len(ids)==2101 and all("SHL/annotations/"+i+".txt" in z.namelist() for i in ids)
full = os.getenv("HOCKEY_FULL") == "1"
if full:
    shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    sample = ids[shard::int(os.environ["SLURM_ARRAY_TASK_COUNT"])]
    tag = os.environ["SLURM_ARRAY_JOB_ID"]+"-"+str(shard)
else:
    sample=random.Random(42).sample(ids,64)
    tag=os.environ["SLURM_JOB_ID"]
cv2.setNumThreads(1)

def prepare(task):
    i,seed,rate,method = task
    img,truth,u=base
    h,w=img.shape[:2]
    mask=(u<rate/100).astype(np.uint8).repeat(32,0).repeat(32,1)[:h,:w].copy()
    raw=img.copy()
    raw[mask>0]=0
    t=time.perf_counter()
    alg={"telea":cv2.INPAINT_TELEA,"ns":cv2.INPAINT_NS}
    x=cv2.inpaint(raw,mask,3,alg[method]) if method in alg else raw
    ms=1000*(time.perf_counter()-t)
    return x,dict(frame=i,seed=seed,rate=rate,method=method,repair_ms=ms,
                  psnr=cv2.PSNR(img,x) if rate else None)

with open("hockey-"+tag+".jsonl","x") as fp, ThreadPoolExecutor(max_workers=6) as pool:
    for i in sample:
        img=cv2.imdecode(np.frombuffer(z.read("SHL/frames/"+i+".jpg"),np.uint8),1)
        h,w=img.shape[:2]
        truth=[]
        for line in z.read("SHL/annotations/"+i+".txt").decode().splitlines():
            if not line.strip(): continue
            cls,*box=line.split()
            assert len(box)==4 and int(cls) in model.names
            truth.append((int(cls),tuple(map(float,box))))
        for seed in range(3 if full else 1):
            u=np.random.default_rng(int(i.replace("-",""),16)+(seed<<128)).random(((h+31)//32,(w+31)//32))
            base=img,truth,u
            tasks=[(i,seed,0,"clean")] if seed==0 else []
            tasks.extend((i,seed,rate,method) for rate in (20,50,80)
                         for method in (["masked","telea","ns"] if full else ["masked","telea"]))
            for x,row in pool.map(prepare,tasks):
                t=time.perf_counter()
                b=model.predict(x,imgsz=640,device=0,conf=.25,verbose=False)[0].boxes.cpu()
                end=time.perf_counter()
                counts=defaultdict(lambda:[0,0,0])
                match(truth,list(zip(map(int,b.cls.tolist()),b.conf.tolist(),b.xywhn.tolist())),counts)
                print(json.dumps(dict(**row,counts=dict(counts),predict_ms=1000*(end-t))),file=fp,flush=True)
