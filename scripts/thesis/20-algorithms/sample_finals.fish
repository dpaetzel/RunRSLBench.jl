#!/usr/bin/env fish


set -l nodes oc222 oc226 oc-compute03

set -l timestamp (date '+%F %T')
set -l logfile "$timestamp Sampling.csv"


set -l obsmodels gamma lognormal
set -l randeffss full none
for obsmodel in $obsmodels
    for randeffs in $randeffss

        # --nodelist only works as I intend it to if --nodes=1.
        set jobid (sbatch \
            --nodelist=(string join "," $nodes) \
            --nodes=1 \
            --export=ALL,NSAMPLE=2000,OBSMODEL=$obsmodel,RANDEFFS=$randeffs \
            scripts/thesis/20-algorithms/sample_finals.sbatch)

        echo "Started $obsmodel $randeffs JOBID=$jobid."
        echo "$obsmodel,$randeffs,$jobid" >> $logfile
        sleep 2
    end
end
