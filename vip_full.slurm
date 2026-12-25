#!/bin/bash
#SBATCH -p gpu --gres=gpu:A100:1 -c 4 --mem=16G -t 01:00:00 --array=0-1 -J vip-full
set -eu
umask 077
export PYTHONPATH="$PWD/ydeps:$PWD"
env/bin/python3.11 -u - <<'PY'
from pathlib import Path
import csv
exec(open("hockey_smoke.py").read().split("z=zipfile")[0])
cv2.setNumThreads(1)
with open("vip-"+os.environ["SLURM_JOB_ID"]+".jsonl","x") as out:
 roots=sorted(Path("vip-htd/mot-challenge-format").glob("*/*/seqinfo.ini"))
 assert len(roots)==22
 for info in roots[int(os.environ["SLURM_ARRAY_TASK_ID"])::2]:
  root=info.parent
  clip=root.name
  length=int(info.read_text().split("seqLength=")[1].splitlines()[0])
  gt=defaultdict(list)
  for row in csv.reader((root/"gt/gt.txt").read_text().splitlines()):
   if row and float(row[6])==1:
    x,y,w,h=map(float,row[2:6])
    gt[int(row[0])].append((0,(x+w/2,y+h/2,w,h)))
  print(root,length,len(gt))
  for i in range(5,length,5):
   frames={t:cv2.imread(str(root/"img1"/f"{t:06}.jpg")) for t in (i-1,i,i+1)}
   assert all(f is not None for f in frames.values()),(clip,i)
   a,b=frames[i-1],frames[i+1]
   if not gt[i]:continue
   for method,img in [("clean",frames[i]),("hold",a),("linear",cv2.addWeighted(a,.5,b,.5,0))]:
    boxes=model.predict(img,imgsz=640,device=0,conf=.25,verbose=False)[0].boxes.cpu()
    counts=defaultdict(lambda:[0,0,0])
    match(gt[i],[(0,v,box) for c,v,box in zip(boxes.cls.tolist(),boxes.conf.tolist(),boxes.xywh.tolist()) if model.names[int(c)] in ("player","goalie")],counts)
    print(json.dumps(dict(split=root.parent.name,clip=clip,frame=i,method=method,counts=counts[0],psnr=None if method=="clean" else cv2.PSNR(frames[i],img))),file=out,flush=True)
PY
