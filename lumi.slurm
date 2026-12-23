#!/bin/bash
#SBATCH --job-name=rap-mm
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --time=00:15:00
#SBATCH --output=rap-mm-%j.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings
base=${RAP_V9_ROOT:-/scratch/project_465002996/clarketa/resilient-rap-v9-20260820}
sif=${LUMI_SIF:-/appl/local/laifs/containers/lumi-multitorch-u24r70f21m50t210-20260731_122833/lumi-multitorch-full-u24r70f21m50t210-20260731_122833.sif}
[[ -r "$sif" ]] || { echo "Set LUMI_SIF to the current LUMI PyTorch container"; exit 1; }
export SINGULARITYENV_PYTHONPATH="${RAP_SITE:-$base/.runtime/lumi/site-packages}"
export SINGULARITYENV_HF_HOME="${RAP_CACHE:-$base/.cache}/huggingface"
export SINGULARITYENV_TRANSFORMERS_CACHE="$SINGULARITYENV_HF_HOME/transformers"
export SINGULARITYENV_SLURM_JOB_ID="${SLURM_JOB_ID:?}"
export SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITYENV_TRANSFORMERS_OFFLINE=1
export SINGULARITYENV_OMP_NUM_THREADS=4
export SINGULARITYENV_YOLO_OFFLINE=true
export SINGULARITYENV_YOLO_AUTOINSTALL=false
unset COHERE_API_KEY
entry=rap.lumi
if [[ ${1:-} == experiment ]]; then
    shift
    srun --gpus-per-task=1 singularity exec "$sif" python3 -m rap.experiments "runs/experiment-$SLURM_JOB_ID" "$@" --cell "${SLURM_ARRAY_TASK_ID:-0}"
    exit
fi
if [[ ${1:-} == route ]]; then
    shift
    input=${1:?supply base signals}
    shift
    srun --gpus-per-task=1 singularity exec "$sif" python3 -m rap run "$input" "runs/route-$SLURM_JOB_ID" "$@"
    exit
fi
if [[ ${1:-} == local ]]; then
    shift
    entry=rap.worker
fi
srun --gpus-per-task=1 singularity exec "$sif" python3 -m "$entry" "runs/lumi-$SLURM_JOB_ID" "$@"
