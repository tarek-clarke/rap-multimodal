"""Submit CPU evaluation followed by job-level accounting."""
import argparse
from pathlib import Path
import subprocess
from .measure import footprint


def submit(*args):
    job = subprocess.check_output(["sbatch","--parsable", *args], text=True).strip().split(";")[0]
    if not job.isdecimal():
        raise ValueError("unexpected job response")
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--account", default="project_465002996")
    parser.add_argument("--intensity", type=float)
    parser.add_argument("--source")
    args = parser.parse_args()
    footprint(None,args.intensity,args.source)
    if not Path("data/stathletes/manifest.json").is_file():
        parser.error("stage data/stathletes first")
    job = submit("-A",args.account,"hockey.slurm")
    print("Replay:",job,flush=True)
    extra = [] if args.intensity is None else ["--intensity",str(args.intensity),"--source",args.source]
    print("Accounting:",submit("-A",args.account,"--dependency=afterok:"+job,
                              "--time=00:05:00","hockey.slurm","account",job,*extra))
