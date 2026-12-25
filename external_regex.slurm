#!/bin/bash
#SBATCH -p gpu --gres=gpu:A100:1 -c 8 --mem=16G -t 00:35:00 -J rap-regex
set -eu
umask 077
export PYTHONPATH="$PWD/ydeps:$PWD"
env/bin/python3.11 -u - <<'PY'
import re
import time
from typing import Dict, List, Tuple

class RegexReconciler:
    def __init__(self):
        self.patterns = {
            "temp": r"temp(erature)?",
            "speed": r"speed|velocity",
            "price": r"price|cost|value",
            "time": r"time(stamp)?|ts",
            "id": r"id|identifier"
        }

    def reconcile(self, original: Dict, drifted: Dict) -> Dict:
        if isinstance(original, list):
            original = {str(i): v for i, v in enumerate(original)}
        elif not isinstance(original, dict):
            original = {}
        if isinstance(drifted, list):
            drifted = {str(i): v for i, v in enumerate(drifted)}
        elif not isinstance(drifted, dict):
            drifted = {}

        start = time.perf_counter()

        orig_keys = set(original.keys())
        drift_keys = set(drifted.keys())

        mapped = []
        unmapped = []
        total_score = 0.0

        for ok in orig_keys:
            matched = False
            for pattern_name, pattern in self.patterns.items():
                if re.search(pattern, ok, re.IGNORECASE):
                    for dk in drift_keys:
                        if re.search(pattern, dk, re.IGNORECASE):
                            mapped.append((ok, dk))
                            total_score += 1.0
                            matched = True
                            break
                if matched:
                    break

            if not matched:
                for dk in drift_keys:
                    if ok.lower() in dk.lower() or dk.lower() in ok.lower():
                        mapped.append((ok, dk))
                        total_score += 0.8
                        matched = True
                        break

            if not matched:
                unmapped.append(ok)

        accuracy = total_score / len(orig_keys) if orig_keys else 0.0
        latency = (time.perf_counter() - start) * 1000

        return {
            "accuracy": accuracy,
            "latency_ms": latency,
            "mapped_fields": mapped,
            "unmapped_fields": unmapped,
            "batch_size": 1
        }

    def reconcile_batch(self, pairs: List[Tuple[Dict, Dict]]) -> List[Dict]:
        start = time.perf_counter()
        results = [self.reconcile(orig, drift) for orig, drift in pairs]
        total_time = (time.perf_counter() - start) * 1000
        per_packet = total_time / len(pairs) if pairs else 0
        for r in results:
            r["latency_ms"] = per_packet
        return results

import hashlib,yaml,pynvml as nv
src=open("hockey_smoke.py").read()
exec(src[:src.index("z=zipfile")])
exec(src[src.index("cv2.setNumThreads"):src.index('with open("hockey-')])
exec("def energy():"+open("bsu_matched.py").read().split("def energy():")[1].split("@torch")[0])
model.to("cuda")
classes={v.lower():k for k,v in model.names.items()}
print(classes)
def digest(b):return hashlib.sha256(b).hexdigest()
old=zipfile.ZipFile("hockey.zip")
seen={digest(old.read(n)) for n in old.namelist() if n.startswith("SHL/frames/") and n.endswith(".jpg")}
for ds in ("neurosoph-x8ul5","hockey-vision"):
 z=zipfile.ZipFile(ds+".zip")
 names=yaml.safe_load(z.read("data.yaml"))["names"]
 wanted=["puck"] if len(names)==1 else ["player","goaltender","puck","referee"]
 rec=RegexReconciler()
 rec.patterns={"keeper":r"^(goalie|goaltender)$","player":r"^player(?: .*)?$"}
 def resolve(label,targets):
  hits=[t for t in targets if rec.reconcile({t:1},{label:1})["mapped_fields"]]
  return hits[0] if len(hits)==1 else None
 start=time.perf_counter()
 routes={k:resolve(k,classes) for k in wanted}
 assert all(routes.values()) and len(set(routes.values()))==len(wanted),routes
 ids={classes[t] for t in routes.values()}
 mapping={n:resolve(n,routes.values()) for n in names}
 print(ds,routes,{n:t for n,t in mapping.items() if t},1000*(time.perf_counter()-start),flush=True)
 prior="1188649" if len(names)==1 else "1188650"
 with open("results/"+ds+"-"+prior+".jsonl") as f:
  expected={r["frame"]:r["sha256"] for r in map(json.loads,f)}
 assert len(expected)==50
 paths=sorted(n for n in z.namelist() if n.startswith("test/images/") and n.lower().endswith((".jpg",".png",".jpeg")))
 paths=list(expected)
 count=0
 with open(ds+"-"+os.environ["SLURM_JOB_ID"]+".jsonl","x") as fp:
  for i in paths:
   b=z.read(i)
   sha=digest(b)
   assert sha==expected[i] and sha not in seen
   seen.add(sha)
   img=cv2.imdecode(np.frombuffer(b,np.uint8),1)
   h,w=img.shape[:2]
   truth=[]
   for line in z.read(i.replace("/images/","/labels/").rsplit(".",1)[0]+".txt").decode().splitlines():
    if not line.strip(): continue
    c,*box=line.split()
    name=mapping[names[int(c)]]
    if name is not None:
     assert len(box)==4
     truth.append((classes[name],tuple(map(float,box))))
   for seed in range(3):
    u=np.random.default_rng(int(sha,16)+(seed<<256)).random(((h+31)//32,(w+31)//32))
    base=img,truth,u
    tasks=[(i,seed,0,"clean")] if seed==0 else []
    tasks.extend((i,seed,r,meth) for r in (20,50,80) for meth in ("masked","telea","ns"))
    for task in tasks:
     x,row=prepare(task)
     e=energy()
     t=time.perf_counter()
     boxes=model.predict(x,imgsz=640,device=0,conf=.25,verbose=False)[0].boxes.cpu()
     ms=1000*(time.perf_counter()-t)
     end=energy()
     counts=defaultdict(lambda:[0,0,0])
     match(truth,[(int(c),v,box) for c,v,box in zip(boxes.cls.tolist(),boxes.conf.tolist(),boxes.xywhn.tolist()) if int(c) in ids],counts)
     print(json.dumps(dict(**row,sha256=sha,counts=dict(counts),predict_ms=ms,gpu_j=end-e if end!=None and e!=None else None)),file=fp,flush=True)
   count+=1
   if count==50:break
 print(ds,count)
 assert count==50
PY
