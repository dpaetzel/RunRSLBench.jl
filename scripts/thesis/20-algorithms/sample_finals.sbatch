#!/usr/bin/env bash
#SBATCH --partition=cpu-prio
#SBATCH --exclude=oc-compute02
#SBATCH --mem-per-cpu=4096M
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --output=output/%x-%A-%a.txt


if [ -n "$(git status --porcelain)" ]; then
    printf "Dirty "
else
    printf "Clean "
fi
echo Git HEAD is at $(git rev-parse HEAD) "\""$(git log -1 --pretty=%B)"\""
echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID}"
echo "{SLURM_ARRAY_JOB_ID}_{SLURM_ARRAY_TASK_ID}=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo hostname="$(hostname)"


if [[ -z "$NSAMPLE" ]]; then
    echo "Slurm ERROR: Must provide NSAMPLE in environment." 1>&2
    exit 1
fi


if [[ -z "$OBSMODEL" ]]; then
    echo "Slurm ERROR: Must provide OBSMODEL in environment." 1>&2
    exit 1
fi


if [[ -z "$RANDEFFS" ]]; then
    echo "Slurm ERROR: Must provide RANDEFFS in environment." 1>&2
    exit 1
fi


opts=()
# [[ ${NOMLFLOW:-0} == 1 ]] && opts+=(--nomlflow)
# [[ ${LARGERN:-0} == 1 ]] && opts+=(--largerN)
# [[ -n ${IDXREPSTART:-} ]] && opts+=(--idx-rep-start="$IDXREPSTART")


# Circumvent weird bug because of XDG_RUNTIME_DIR pointing to unwritable folder.
# Default mode of `srun` is to make all env vars available to the process so
# this is made available to `nix develop`.
export XDG_RUNTIME_DIR=~/XDG_RUNTIME_DIR
srun nix develop --impure --command \
    j. \
    --threads=8 \
    scripts/thesis/20-algorithms/sample_finals.jl \
    mae \
    "${opts[@]}" \
    --nsample="$NSAMPLE" \
    --nchains=4 \
    --obsmodel="$OBSMODEL" \
    --randeffs="$RANDEFFS" \
    "100"
