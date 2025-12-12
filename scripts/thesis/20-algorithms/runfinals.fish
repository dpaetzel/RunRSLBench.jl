#!/usr/bin/env fish

# Parse flags.
argparse 'largerN' -- $argv
or exit 1

# Set up passthrough.
set -l largern
if set -q _flag_largerN
    set largern 1
else
    set largern 0
end

# Parse first argument as a rep count.
#
# Check if rep count argument was provided.
if test (count $argv) -lt 1
    echo "Error: No argument provided" >&2
    echo "Expected: NREPS" >&2
    exit 1
end
# Check if rep count it's a positive integer.
if not string match -qr '^[1-9][0-9]*$' -- $argv[1]
    echo "Error: '$argv[1]' is not a positive integer" >&2
    echo "Expected: NREPS" >&2
    exit 1
end
set nreps $argv[1]


if test (count $argv) -gt 1
    # Check if rep count it's a positive integer.
    if not string match -qr '^[1-9][0-9]*$' -- $argv[2]
        echo "Error: '$argv[2]' is not a positive integer" >&2
        echo "Expected: IDXREPSTART" >&2
        exit 1
    end
    set idxrepstart $argv[2]
end

set timestamp (date '+%F %T')

set -l nodes oc222 oc226 oc-compute03

# Pkg.add(url=\"https://github.com/dpaetzel/MLFlowClient.jl#paging-loop\");\
# Submit setup jobs (one per node).
set -l cmd_setup 'nix develop --impure --command julia --project=. --eval "\
    using Pkg;\
    Pkg.update(\"MLFlowClient\");\
    Pkg.update(\"MLFlowUtils\");\
    Pkg.add(url=\"https://github.com/dpaetzel/LandscapeSimple.jl#main\");\
    Pkg.resolve();\
    Pkg.instantiate();\
    Pkg.build(\"PyCall\")"'
set -l jids_setup
for node in $nodes
    set jid (sbatch \
        --partition=cpu-prio \
        --nodelist=$node \
        --cpus-per-task=2 \
        --output="output/setup-%A_%a.txt" \
        --mem-per-cpu=2G \
        --time=00:20:00 \
        --job-name=setup-"$node" \
        --wrap "$cmd_setup")
    echo "Setup on $node got JobID $jid ."
    set jids_setup $jids_setup $jid
    sleep 1
end

# Turn JobIDs into a colon-separated dependency string.
set deps (string join ":" $jids_setup)

# Submit the actual jobs.
set logfile "$timestamp Finals.csv"
set csvfile (realpath (dirname (status -f)))/finals.csv
# Skip header (tail +1 to include header)
for line in (tail -n +2 $csvfile)
    set parts (string split ',' $line)
    set algorithm $parts[1]
    set variant $parts[2]

    set jobid (sbatch \
        # --nodelist only works as I intend it to if --nodes=1.
        --nodelist=(string join "," $nodes) \
        --nodes=1 \
        --dependency=afterok:$deps \
        --export=ALL,ALGORITHM=$algorithm,VARIANT=$variant,NREPS=$nreps,IDXREPSTART=$idxrepstart,LARGERN=$largern \
        scripts/thesis/20-algorithms/runfinals.sbatch)
    echo "Started $algorithm $variant JOBID=$jobid."
    echo "$algorithm,$variant,$jobid" >> $logfile
    sleep 2
end
