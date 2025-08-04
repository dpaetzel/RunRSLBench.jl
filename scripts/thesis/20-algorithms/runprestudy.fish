#!/usr/bin/env fish

set timestamp (date '+%F %T')
set logfile "$timestamp Prestudy.csv"
set csvfile (realpath (dirname (status -f)))/prestudy.csv

# Skip header (tail +1 to include header)
for line in (tail -n +2 $csvfile)
    set parts (string split ',' $line)
    set algorithm $parts[1]
    set variant $parts[2]

    set jobid (sbatch --export=ALL,ALGORITHM=$algorithm,VARIANT=$variant scripts/thesis/20-algorithms/runprestudy.sbatch)
    echo "Started $algorithm $variant JOBID=$jobid."
    echo "$algorithm,$variant,$jobid" >> $logfile
    sleep 2
end
