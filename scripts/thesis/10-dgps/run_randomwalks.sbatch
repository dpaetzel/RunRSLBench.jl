#!/usr/bin/env bash
#SBATCH --partition=cpu-prio
#SBATCH --mem-per-cpu=10G
#SBATCH --cpus-per-task=1
#SBATCH --time=4-00:00:00
#SBATCH --array=1-40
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
echo hostname=$(hostname)


# Get the array task ID from the Slurm array.
idxdgps=$SLURM_ARRAY_TASK_ID


# Circumvent weird bug because of XDG_RUNTIME_DIR pointing to unwritable folder.
# Default mode of `srun` is to make all env vars available to the process so
# this is made available to `nix develop`.
export XDG_RUNTIME_DIR=~/XDG_RUNTIME_DIR
srun nix develop --impure --command bash -c "
    just randomwalks ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} $idxdgps
"
