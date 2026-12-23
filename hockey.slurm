#!/bin/bash
#SBATCH --job-name=rap-hockey
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=hockey-%j.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
py=${RAP_PYTHON:-python3}
if [[ ${1:-} == experiment ]]; then
    shift
    "$py" -m rap.experiments "runs/experiment-$SLURM_JOB_ID" "$@" --cell "${SLURM_ARRAY_TASK_ID:-0}"
    exit
fi
if [[ ${1:-} == rerank ]]; then
    shift
    "$py" -m rap.rerank "runs/rerank-$SLURM_JOB_ID" "$@"
    exit
fi
if [[ ${1:-} == account ]]; then
    job=$2
    shift 2
    "$py" -m rap.measure "$job" "runs/hockey-$job/energy.json" "$@"
    exit
fi
out=runs/hockey-${SLURM_JOB_ID:?}
mkdir -p "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m rap.hockey "$out/frozen"
f=$out/frozen
"$py" -m rap.game_events "$f" "$out/events"
"$py" -m rap.trajectory "$f/shots.jsonl" "$out/trajectory.json"
for candidate in crossing sustained; do
    "$py" -m rap run "$f/$candidate.jsonl" "$out/$candidate" --targets tracking
done
"$py" -m rap run "$f/near.jsonl" "$out/comparison" --targets tracking \
    --candidate "near=$f/near.jsonl" --candidate "crossing=$f/crossing.jsonl" \
    --candidate "sustained=$f/sustained.jsonl" "$@"
"$py" -m rap.report "$out"
