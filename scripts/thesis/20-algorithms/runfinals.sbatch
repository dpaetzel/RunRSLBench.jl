#!/usr/bin/env bash
#SBATCH --partition=cpu-prio
#SBATCH --exclude=oc-compute02
#SBATCH --mem-per-cpu=1250M
#SBATCH --cpus-per-task=8
#SBATCH --time=4-00:00:00
#SBATCH --array=1-80%100
#SBATCH --output=output/%x-%A-%a.txt


# #SBATCH --nodelist=oc-compute03
# #SBATCH --nodes=1
# #SBATCH --array=1-200%30


if [ -n "$(git status --porcelain)" ]; then
    printf "Dirty "
else
    printf "Clean "
fi
echo Git HEAD is at $(git rev-parse HEAD) "\""$(git log -1 --pretty=%B)"\""
echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID}"
echo "{SLURM_ARRAY_JOB_ID}_{SLURM_ARRAY_TASK_ID}=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo hostname=$(hostname)


if [[ -z "$ALGORITHM" ]]; then
    echo "Slurm ERROR: Must provide ALGORITHM in environment." 1>&2
    exit 1
fi


if [[ -z "$VARIANT" ]]; then
    echo "Slurm ERROR: Must provide VARIANT in environment." 1>&2
    exit 1
fi


if [[ -z "$NREPS" ]]; then
    echo "Slurm ERROR: Must provide NREPS in environment." 1>&2
    exit 1
fi


opts=()
[[ ${NOMLFLOW:-0} == 1 ]] && opts+=(--nomlflow)
[[ ${LARGERN:-0} == 1 ]] && opts+=(--largerN)
[[ -n ${IDXREPSTART:-} ]] && opts+=(--idx-rep-start="$IDXREPSTART")


# Circumvent weird bug because of XDG_RUNTIME_DIR pointing to unwritable folder.
# Default mode of `srun` is to make all env vars available to the process so
# this is made available to `nix develop`.
export XDG_RUNTIME_DIR=~/XDG_RUNTIME_DIR
srun nix develop --impure --command \
    j. \
    scripts/thesis/20-algorithms/runfinals.jl \
    --name-run="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" \
    --nreps="$NREPS" \
    "${opts[@]}" \
    "$ALGORITHM" \
    "$VARIANT" \
    "$SLURM_ARRAY_TASK_ID"
