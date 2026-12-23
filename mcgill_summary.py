"""Validate McGill E2 bundles against E5 and write compact derived summaries."""
import json, math
from pathlib import Path

root=Path("runs/mcgill-1185930")
expected={f"e2-1185930-{s}-{fault}-{cell}" for s in range(6) for fault in ("drop","burst") for cell in (4,10,16)}
found={p.name for p in root.glob("e2-*") if (p/"results.json").is_file()}
assert found==expected,(len(found),expected-found)
route=json.loads((root/"route-1185936.json").read_text())
assert len(route["results"])==108
cells={}
for d in route["results"]:
    key=(d["rate"],d["block"])
    c=cells.setdefault(key,dict(n=0,masked=0,hold=0,velocity=0,router=0,oracle=0,clips=set(),seeds=set()))
    c["n"]+=d["n"]; c["masked"]+=d["n"]+d["missed"]
    c["clips"].add(d["clip"]); c["seeds"].add(d["seed"])
    for k in ("hold","velocity","router","oracle"): c[k]+=d[k]
assert all(c["clips"]=={"CAR_VS_BOS_2019_001","CAR_VS_BOS_2019_002","PIT_VS_WAS_2016_001"} and c["seeds"]==set(range(42,48)) for c in cells.values())
for (rate,block),c in sorted(cells.items()):
    print(rate,block,round(c["n"]/c["masked"],4),*[round(math.sqrt(c[k]/c["n"]),2) for k in ("hold","velocity","router","oracle")])
