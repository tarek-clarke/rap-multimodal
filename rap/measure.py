"""Policy latency summaries and whole-job accounting, never per-model attribution."""
import argparse
import json
import math
from pathlib import Path
import subprocess


def latency(times):
    ordered = sorted(times)
    if not ordered:
        return {}
    return {f"latency_p{p}_ms":ordered[math.ceil(len(ordered)*p/100)-1]/1e6
            for p in (50,95,99)} | {"latency_mean_ms":sum(ordered)/len(ordered)/1e6}


def footprint(joules, intensity=None, source=None):
    if intensity is not None and (not math.isfinite(intensity) or intensity < 0 or not source):
        raise ValueError("specify nonnegative gCO2e/kWh and a documented factor source")
    kwh = joules/3_600_000 if joules is not None else None
    return dict(energy_j=joules, energy_kwh=kwh, intensity_gco2e_kwh=intensity,
                intensity_source=source, estimated_gco2e=None if kwh is None or intensity is None
                else kwh*intensity)


def accounting(job):
    if not job.isdecimal():
        raise ValueError("expected single numeric Slurm job ID")
    try:
        raw = subprocess.check_output(["sacct","-nP","-j",job,
            "--format=JobIDRaw,State,ElapsedRaw,ConsumedEnergyRaw"], text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None, "sacct unavailable"
    for line in raw.splitlines():
        fields = line.strip().split("|")
        if len(fields) >= 4 and fields[0] == job and fields[1] == "COMPLETED":
            if fields[3].isdigit() and 0 < int(fields[3]) < 2**63:
                return int(fields[3]), "Slurm ConsumedEnergyRaw"
    return None, "completed parent job energy unavailable or zero"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("output", type=Path)
    p.add_argument("--intensity",type=float)
    p.add_argument("--source")
    args = p.parse_args()
    joules, status = accounting(args.job)
    report = dict(job=args.job, status=status, scope="Slurm job; not per-policy or cloud",
                  **footprint(joules,args.intensity,args.source))
    with args.output.open("x") as f:
        json.dump(report,f,indent=2)
    print(report)
