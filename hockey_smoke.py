"""In-dataset sensitivity only. No verified holdout."""
import os, time, random, zipfile, json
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
sample=random.Random(42).sample(ids,64)
cv2.setNumThreads(2)
with open("hockey-"+os.environ["SLURM_JOB_ID"]+".jsonl","x") as fp:
    for i in sample:
        img=cv2.imdecode(np.frombuffer(z.read("SHL/frames/"+i+".jpg"),np.uint8),1)
        h,w=img.shape[:2]
        truth=[]
        for line in z.read("SHL/annotations/"+i+".txt").decode().splitlines():
            if not line.strip(): continue
            cls,*box=line.split()
            assert len(box)==4 and int(cls) in model.names
            truth.append((int(cls),tuple(map(float,box))))
        u=np.random.default_rng(int(i.replace("-",""),16)).random(((h+31)//32,(w+31)//32))
        for rate in [0,20,50,80]:
            mask=(u<rate/100).astype(np.uint8).repeat(32,0).repeat(32,1)[:h,:w].copy()
            raw=img.copy()
            raw[mask>0]=0
            for method in (["masked","telea"] if rate else ["clean"]):
                t=time.perf_counter()
                x=cv2.inpaint(raw,mask,3,cv2.INPAINT_TELEA) if method=="telea" else raw
                mid=time.perf_counter()
                b=model.predict(x,imgsz=640,device=0,conf=.25,verbose=False)[0].boxes.cpu()
                end=time.perf_counter()
                counts=defaultdict(lambda:[0,0,0])
                match(truth,list(zip(map(int,b.cls.tolist()),b.conf.tolist(),b.xywhn.tolist())),counts)
                print(json.dumps(dict(frame=i,rate=rate,method=method,counts=dict(counts),
                    psnr=cv2.PSNR(img,x) if rate else None,repair_ms=1000*(mid-t),
                    predict_ms=1000*(end-mid))),file=fp,flush=True)
