"""Run inside the TalTech pilot directory with the original clip and SSDLite weights."""
import hashlib, json, os, random, time
from pathlib import Path
import av
import torch
import pynvml as nv
from torchvision.models.detection import ssdlite320_mobilenet_v3_large

out = Path("matched-" + os.environ["SLURM_JOB_ID"])
out.mkdir()
assert hashlib.sha256(Path("bsu.webm").read_bytes()).hexdigest() == "037719fe9e59f02bad037de0cb7860bacc95aba5bd5cbcc4d5ea3898bb76c0eb"
model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=91)
model.load_state_dict(torch.load("detector.pth", map_location="cpu", weights_only=True))
model.eval().cuda()
frames = []
for f in av.open("bsu.webm").decode(video=0):
    if f.time >= len(frames)/5:
        frames.append(torch.from_numpy(f.reformat(width=640,height=360,format="rgb24").to_ndarray()))
assert len(frames) == 331
x = torch.stack(frames).cuda().permute(0,3,1,2).float()/255

def energy():
    try:
        nv.nvmlInit()
        uid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        handle = nv.nvmlDeviceGetHandleByUUID("GPU-"+uid)
        return nv.nvmlDeviceGetTotalEnergyConsumption(handle)/1000
    except Exception:
        return None

@torch.inference_mode()
def counts(images):
    outputs = []
    for batch in images.split(16):
        for p in model(list(batch)):
            outputs.append(((p["labels"] == 1) & (p["scores"] >= .5)).sum())
    return torch.stack(outputs).cpu()

reference = counts(x)
order = list(range(1,330))
random.Random(42).shuffle(order)
with (out/"scores.jsonl").open("x") as fp:
    for rate in range(5,100,5):
        ids = sorted(order[:round(329*rate/100)])
        kept = torch.tensor(sorted(set(range(331))-set(ids)),device="cuda")
        i = torch.tensor(ids,device="cuda")
        j = torch.searchsorted(kept,i)
        l,r = kept[j-1],kept[j]
        w = ((i-l)/(r-l))[:,None,None,None]
        methods = ["hold","average","linear","adaptive"]
        random.Random(rate).shuffle(methods)
        for method in methods:
            torch.cuda.synchronize()
            start = energy()
            t = time.perf_counter()
            a = x[l]
            if method == "hold":
                y = a
            elif method == "average":
                y = (a+x[r])/2
            else:
                b = x[r]
                y = torch.lerp(a,b,w)
                if method == "adaptive":
                    cut = (a-b).abs().mean((1,2,3),keepdim=True) > .12
                    y = torch.where(cut,torch.where(w<=.5,a,b),y)
            torch.cuda.synchronize()
            mid = time.perf_counter()
            pred = counts(y)
            stop = time.perf_counter()
            end = energy()
            err = (pred-reference[ids]).abs().float()
            print(json.dumps(dict(rate=rate,method=method,ids=ids,counts=pred.tolist(),
                original=reference[ids].tolist(),mae=err.mean().item(),
                psnr=(-10*torch.log10((y-x[i]).square().mean())).item(),
                recovery_ms=1000*(mid-t),detector_transfer_ms=1000*(stop-mid),
                device_j=None if None in (start,end) else end-start)),file=fp,flush=True)
