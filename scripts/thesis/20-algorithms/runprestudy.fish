#!/usr/bin/env fish

set timestamp (date '+%F %T')
set logfile "$timestamp Prestudy.csv"

set jobid (sbatch --export=ALL,ALGORITHM=DT,VARIANT=ae scripts/thesis/20-algorithms/runprestudy.sbatch)
echo Started DT ae JOBID=$jobid.
echo DT,ae,$jobid >> $logfile
sleep 2


for popsize in 100 200 400 800
    set variant "N$popsize"
    set jobid (sbatch --export=ALL,ALGORITHM=XCSF,VARIANT=$variant scripts/thesis/20-algorithms/runprestudy.sbatch)
    echo Started XCSF $variant JOBID=$jobid.
    echo XCSF,$variant,$jobid >> $logfile
    sleep 2
end


for s in sl st
    for x in xs xc x0
        for m in ml mh
            set variant "$s-$x-$m"
            set jobid (sbatch --export=ALL,ALGORITHM=MGA,VARIANT=$variant scripts/thesis/20-algorithms/runprestudy.sbatch)
            echo Started MGA $variant JOBID=$jobid.
            echo MGA,$variant,$jobid >> $logfile
            sleep 2
        end
    end
end
