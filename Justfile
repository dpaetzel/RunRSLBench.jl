now := `date +%s`
remote_data_dir := "/data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/data"
remote_plot_dir := "/data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/plots"
# Required if I use GLMakie on NixOS.
# julia := "LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/run/opengl-driver/lib/ julia"
julia := "julia"


# Start a Julia REPL for this project.
repl:
    @# Interestingly, I need to provide `--interactive` when I provide `-L startup.jl`
    {{julia}} --startup-file=no -L startup.jl --project=. --interactive


# TODO Consider getting this fetch alternative to work (rsync is slow on many
# files)
# ssh ocadmin@oc222.informatik.uni-augsburg.de "sudo -u hoffmada tar
# --directory=/data/oc222/hoffmada/RSLModels.jl/ --create --gzip --file=- data"
# | pv | tar --directory=data-new --extract --gzip --file=- data

# Make sure this project's Julia environment is all set up.
setup:
    flock /tmp/RunRSLBench-just-setup.lock sh -c '\
        set -e; \
        echo "Acquired lock."; \
        {{julia}} --project=. --eval "using Pkg; Pkg.instantiate()"; \
        {{julia}} --project=. --eval "using Pkg; Pkg.build(\"PyCall\")"; \
        echo "Setup complete."; \
    '


gencondsets DX rcm boxfrom="" jobid="": setup
    #!/usr/bin/env bash
    # Set to default value of 3 if not set (need at least 2 processes for
    # sampling and writing files).
    : ${SLURM_CPUS_PER_TASK:=2}
    procs=$((SLURM_CPUS_PER_TASK - 1))
    {{julia}} --procs=$procs --project=. \
        scripts/thesis/10-dgps/gencondsets.jl --jobid={{jobid}} --boxfrom={{boxfrom}} {{DX}} {{rcm}}


gencondsets_fabs DX rcm jobid="": setup
    #!/usr/bin/env bash
    # Set to default value of 3 if not set (need at least 2 processes for
    # sampling and writing files).
    : ${SLURM_CPUS_PER_TASK:=2}
    procs=$((SLURM_CPUS_PER_TASK - 1))
    {{julia}} --procs=$procs --project=. \
        scripts/thesis/10-dgps/gencondsets.jl --fixed-abs --jobid={{jobid}} {{DX}} {{rcm}}


gendgps jobid jobidpilot="": setup
    {{julia}} --project=. \
        scripts/thesis/10-dgps/gendgps.jl --jobidpilot={{jobidpilot}} {{jobid}}


genalldatasets jobid: setup
    {{julia}} --project=. \
        scripts/thesis/10-dgps/genalldatasets.jl

computemaebounds idxdgp reusegit: setup
    {{julia}} --project=. \
        scripts/thesis/10-dgps/computemaebounds.jl {{idxdgp}} {{reusegit}}

runprestudy alg variant idx name_run: setup
    {{julia}} --project=. scripts/thesis/20-algorithms/runprestudy.jl --name-run={{name_run}} {{alg}} {{variant}} {{idx}}


randomwalks jobid idxdgps: setup
    {{julia}} --project=. scripts/thesis/10-dgps/randomwalks.jl --jobid={{jobid}} --idxdgps={{idxdgps}} --reload


analyse_N jobid: setup
    {{julia}} --project=. scripts/thesis/10-dgps/analyse_N.jl


# Fetch the latest simulation results.
fetch:
    @# Make sure that we don't mess up existing files.
    find data/ -type f -perm /u=w,g=w,o=w -exec chmod a-w {} +
    @# Abuse my own root access for faster transfers.
    if [[ $(hostname) = sokrates ]]; then \
        rsync --rsh="ssh -F /dev/null -i ~/.ssh/id_rsa.ocadmin" -avh --rsync-path="sudo -u hoffmada rsync" --progress ocadmin@oc-compute03.informatik.uni-augsburg.de:/data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/data/10-dgps/ data/10-dgps; \
    else \
        rsync -avh --rsync-path="sudo -u hoffmada rsync" --progress ocadmin@oc-compute03.informatik.uni-augsburg.de:{{remote_data_dir}}/10-dgps/ data/10-dgps; \
    fi
    @# Make sure that we don't mess up existing files.
    find data/ -type f -perm /u=w,g=w,o=w -exec chmod a-w {} +

# Fetch plots.
fetchplots:
    @# Abuse my own root access for faster transfers.
    if [[ $(hostname) = sokrates ]]; then \
        rsync --rsh="ssh -F /dev/null -i ~/.ssh/id_rsa.ocadmin" -avh --rsync-path="sudo -u hoffmada rsync" --progress ocadmin@oc-compute03.informatik.uni-augsburg.de:{{remote_plot_dir}}/ plots-remote; \
    else \
        rsync -avh --rsync-path="sudo -u hoffmada rsync" --progress ocadmin@oc-compute03.informatik.uni-augsburg.de:{{remote_plot_dir}}/ plots-remote; \
    fi

statesum fname:
    #!/usr/bin/env bash
    cat "{{fname}}" \
        | cut -d , -f 3 \
        | xargs -n1 sacct --format=JobID,State,ExitCode,Reason --noheader -j \
        | grep -v '\.' \
        | awk '
            /PENDING/   {pending++};
            /RUNNING/   {running++};
            /CANCELLED/ {cancelled++};
            /COMPLETED/ {completed++};
            /FAILED/    {failed++; print "FAILED:", $2, "JobID:", $1};
            END {
                total = pending + running + cancelled + completed + failed;
                print "PENDING:", pending+0;
                print "RUNNING:", running+0;
                print "CANCELLED:", cancelled+0;
                print "COMPLETED:", completed+0;
                print "FAILED:", failed+0
                print "TOTAL:", total
            }
        ';

state fname:
    #!/usr/bin/env fish
    for jobid in (cat "{{fname}}" | cut -d , -f 3)
        sacct --array --format=JobID,State,ExitCode,Reason --noheader -j $jobid \
        | grep -v '\.' \
        | awk -v jobid=$jobid '
            /PENDING/   {pending++};
            /RUNNING/   {running++};
            /CANCELLED/ {cancelled++};
            /COMPLETED/ {completed++};
            /FAILED/    {failed++; print "FAILED:", $2, "JobID:", $1};
            END {
                total = pending + running + cancelled + completed + failed;
                print jobid ":", "  ⏰", pending+0, "  ⌛️", running+0, "  ❎", cancelled+0, "  ✅", completed+0, "  ❌", failed+0, "  Σ", total+0
            }
        ';
    end
