now := `date +%s`
remote_data_dir := "/data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/data"


# Start a Julia REPL for this project.
repl:
    @# Interestingly, I need to provide `--interactive` when I provide `-L startup.jl`
    julia --startup-file=no -L startup.jl --project=. --interactive


# TODO Consider getting this fetch alternative to work (rsync is slow on many
# files)
# ssh ocadmin@oc222.informatik.uni-augsburg.de "sudo -u hoffmada tar
# --directory=/data/oc222/hoffmada/RSLModels.jl/ --create --gzip --file=- data"
# | pv | tar --directory=data-new --extract --gzip --file=- data

# Make sure this project's Julia environment is all set up.
setup name_run:
    #!/usr/bin/env fish
    # Threadsafe(r than the default). This may be run more than once in parallel
    # by Slurm.
    if not set -q SLURM_ARRAY_JOB_ID
        set SLURM_ARRAY_JOB_ID noslurm
    end
    set fpath_lock ~/JULIALOCK-$SLURM_ARRAY_JOB_ID
    echo "Waiting for lock $fpath_lock …"
    while not mkdir $fpath_lock 2>/dev/null
        sleep 1
    end
    echo "Acquired lock $fpath_lock."
    and julia --project=. --eval "using Pkg; Pkg.update(\"RSLModels\")"
    and julia --project=. --eval "using Pkg; Pkg.update(\"MGARegressors\")"
    and julia --project=. --eval "using Pkg; Pkg.instantiate()"
    and julia --project=. --eval "using Pkg; Pkg.build(\"PyCall\")"
    echo "Relinquishing lock $fpath_lock …"
    rmdir $fpath_lock
    echo "Relinquished lock $fpath_lock."


gencondsets DX rcm jobid="": (setup jobid)
    #!/usr/bin/env bash
    # Set to default value of 3 if not set (need at least 2 processes for
    # sampling and writing files).
    : ${SLURM_CPUS_PER_TASK:=2}
    procs=$((SLURM_CPUS_PER_TASK - 1))
    julia --procs=$procs --project=. \
        scripts/thesis/10-dgps/gencondsets.jl --jobid={{jobid}} {{DX}} {{rcm}}


gencondsets_fabs DX rcm jobid="": (setup jobid)
    #!/usr/bin/env bash
    # Set to default value of 3 if not set (need at least 2 processes for
    # sampling and writing files).
    : ${SLURM_CPUS_PER_TASK:=2}
    procs=$((SLURM_CPUS_PER_TASK - 1))
    julia --procs=$procs --project=. \
        scripts/thesis/10-dgps/gencondsets.jl --fixed-abs --jobid={{jobid}} {{DX}} {{rcm}}


gendgps jobid: (setup jobid)
    julia --project=. \
        scripts/thesis/10-dgps/gendgps.jl {{jobid}}


rundton alg variant idx name_run: (setup name_run)
    julia --project=. scripts/thesis/20-algorithms/rundton.jl --name-run={{name_run}} {{alg}} {{variant}} {{idx}}


# Fetch the latest simulation results.
fetch:
    @# Make sure that we don't mess up existing files.
    fd --type f . data --exec chmod a-w '{}'
    @# Abuse my own root access for faster transfers.
    rsync -avh --rsync-path="sudo -u hoffmada rsync" --progress ocadmin@oc-compute03.informatik.uni-augsburg.de:{{remote_data_dir}}/10-dgps/ data/10-dgps
    @# Make sure that we don't mess up existing files.
    fd --type f . data --exec chmod a-w '{}'


# Push locally processed data to Slurm cluster.
# push:
    @# Make sure that we don't mess up existing files.
    # ssh ocadmin@oc-compute03.informatik.uni-augsburg.de sudo -u hoffmada fish -c "cd /home/hoffmada; fd --type f . {{remote_data_dir}} --exec chmod a-w '{}'"
    # ssh ocadmin@oc-compute03.informatik.uni-augsburg.de sudo -u hoffmada sh -c "cd {{remote_data_dir}}; fd --type f . . --exec chmod a-w '{}'"
    # ssh ocadmin@oc-compute03.informatik.uni-augsburg.de sudo -u hoffmada sh -c "cd {{remote_data_dir}} && pwd"
    # ssh ocadmin@oc-compute03.informatik.uni-augsburg.de sudo -u hoffmada sh -c "cd {{remote_data_dir}} && pwd"

    # # ssh ocadmin@oc-compute03.informatik.uni-augsburg.de "sudo -u hoffmada "
    # @# Create dir if it does not exist yet.
    # ssh ocadmin@oc222.informatik.uni-augsburg.de sudo -u hoffmada mkdir -p {{remote_data_dir}}/10-dgps/gencondsets/
    # @# Abuse my own root access for faster transfers.
    # rsync -avh --rsync-path="sudo -u hoffmada rsync" data/10-dgps ocadmin@oc-compute03.informatik.uni-augsburg.de:{{remote_data_dir}}/10-dgps
    # @# Make sure that we don't mess up existing files.
    # ssh ocadmin@oc-compute03.informatik.uni-augsburg.de sudo -u hoffmada fd --type f . {{remote_data_dir}} --exec chmod a-w '{}'
