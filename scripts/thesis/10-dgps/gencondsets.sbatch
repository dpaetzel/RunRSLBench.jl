#!/usr/bin/env bash
#SBATCH --partition=cpu-prio
#SBATCH --mem-per-cpu=14G
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --array=0-7
#SBATCH --output=output/%x-%A-%a.txt


# Note that for earlier versions (genkdata.jl) we needed roughly 6-7GB RAM per
# (hard-)worker (at DX=14) (one worker only writes the file and is not counted
# as a hard-worker) and a little bit on top for the soft worker. This new
# version looks similar (27GB for 5 hard-workers for DX=13).
#
# At the same time, we want required RAM to be small enough that tasks fit on
# any node and maybe small enough that they fit into schedule holes.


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

if [[ -z "$PILOT" ]]; then
    echo "No pilot run JOBID given, proceeding without parameter boxes"
fi

# Define the configurations. Recall that you have to adjust the Slurm array
# definition above if you change this.
DXs=(2 5 8 11)
rcms=(0.5 0.8)

# Get the array task ID from the Slurm array.
idx_task=$SLURM_ARRAY_TASK_ID

# Compute DX and rcm based on the array task ID.
idx_DX=$((idx_task / ${#rcms[@]}))
idx_rcm=$((idx_task % ${#rcms[@]}))
DX=${DXs[$idx_DX]}
rcm=${rcms[$idx_rcm]}

echo DX=$DX rcm=$rcm


# Circumvent weird bug because of XDG_RUNTIME_DIR pointing to unwritable folder.
# Default mode of `srun` is to make all env vars available to the process so
# this is made available to `nix develop`.
export XDG_RUNTIME_DIR=~/XDG_RUNTIME_DIR
srun nix develop --impure --command bash -c "
    just gencondsets $DX $rcm \"$PILOT\" ${SLURM_ARRAY_JOB_ID}
"
