#!/usr/bin/env fish


function res
    scontrol show nodes | grep -E '(^NodeName|State|CfgTRES|AllocTRES)'
end


function q
    squeue -o "%.18i %.9P %.8u %.2t %.10M %.5D %.4C %.10m %.12n %.12N %.10Q %.19L %.19S %.19e %R" $argv
end


function acct
    sacct --format=User,JobID,Jobname,partition,state,time,start,end,elapsed,MaxRss,MaxVMSize,nnodes,ncpus,nodelis $argv
end


function rep
    sreport --all_clusters --tres=ALL user Top
end


function avg
    set user $argv[1]

    echo "Computing expected time for user $user"

    sacct -u $user -o State,ElapsedRaw $argv[2..] | rg -i completed | awk '{ print $2 }' | read -lz secs

    set avg (math '(' (echo $secs | paste --delimiter + -s) 0 ')' / (echo $secs | wc -l) / 60)

    # squeue -u $user -h -t pending,running -r -O "state" | uniq -c

    # Compute the number of running and pending jobs.
    squeue -u $user -h -t pending,running -r -O "state" | uniq -c | awk '{ print $1 }' | read -lz jobs

    # Sum the number of running and pending jobs.
    set n_jobs (math '(' (echo $jobs | paste --delimiter + -s) 0 ')')

    # Sum the number of running and pending jobs and multiply by avg job length.
    set exp_time (math $n_jobs '*' $avg / 60)

    # Get the number of running jobs.
    set n_running (squeue | grep "$user .* R " | wc -l)

    echo Average job length until completion is $avg min.
    echo "There are $n_jobs jobs left (pending or running)."
    echo "Expected total running time:" (math --scale=2 $exp_time) h.
    echo If $n_running jobs could be kept running in parallel: (math --scale=2 $exp_time / $n_running) h
end

function watch -a jobid
    echo $jobid
    # set a (squeue --user hoffmada -O JobArrayID --noheader --jobs=$jobid | sort | head -1 | sed 's/_.*//')
    # set b (squeue --user hoffmada -O JobArrayID --noheader --jobs=$jobid | sort | tail -1 | sed 's/_.*//')
    command watch "fish -c 'sac --job $jobid | grep -v \"COMPLETED\|RUNNING\|PENDING\"'"
end

function study
    cat $argv[1] | awk -F , '{ print "-j", $3 }' | xargs sacct --format=JobID,state,elapsed,node
end

if set -q argv[1]
    set cmd $argv[1]
    set -e argv[1]

    switch $cmd
        case res
            res $argv
        case q
            q $argv
        case acct
            acct $argv
        case rep
            rep $argv
        case avg
            avg $argv
        case watch
            watch $argv
        case study
            study $argv
        case '*'
            echo "Unknown command: $cmd"
    end
else
    echo "No command specified. Provide one of res, q, acct, rep, avg, watch."
end
