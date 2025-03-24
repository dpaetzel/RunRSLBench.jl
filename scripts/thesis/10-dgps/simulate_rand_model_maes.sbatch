#!/usr/bin/env bash
#SBATCH --partition=cpu-prio
#SBATCH --mem-per-cpu=4G
#SBATCH --cpus-per-task=6
#SBATCH --time=4-00:00:00
#SBATCH --array=1-10
#SBATCH --output=output/%x-%A-%a.txt


set -euo pipefail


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
idxtask=$SLURM_ARRAY_TASK_ID


nworkers=$((SLURM_CPUS_PER_TASK - 1))
# We have a total of 200/5 = 40 groups. `ngroups` is how many should run within
# each Slurm array task.
ngroups=$((40 / SLURM_ARRAY_TASK_COUNT))
idxstart=$(((idxtask - 1) * ngroups + 1))
echo nworkers=$nworkers ngroups=$ngroups idxstart=$idxstart


# Circumvent weird bug because of XDG_RUNTIME_DIR pointing to unwritable folder.
# Default mode of `srun` is to make all env vars available to the process so
# this is made available to `nix develop`.
export XDG_RUNTIME_DIR=~/XDG_RUNTIME_DIR
srun nix develop --impure --command bash -c "
    simulate_rand_model_maes $nworkers $ngroups $idxstart
"
