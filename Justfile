now := `date +%s`
remote_data_dir := "/data/oc222/hoffmada/RunRSLBench.jl/data"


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
setup:
    #!/usr/bin/env fish
    # Threadsafe(r than the default). This may be run more than once in parallel
    # by Slurm.
    set fpath_lock ~/JULIALOCK
    echo "Waiting for lock $fpath_lock …"
    while not mkdir $fpath_lock 2>/dev/null
        sleep 1
    end
    echo "Acquired lock $fpath_lock."
    and julia --project=. --eval "using Pkg; Pkg.instantiate()"
    echo "Relinquishing lock $fpath_lock …"
    rmdir ~/JULIALOCK
    echo "Relinquished lock $fpath_lock."


gencondsets DX rcm jobid="": setup
    #!/usr/bin/env bash
    # Set to default value of 3 if not set (need at least 2 processes for
    # sampling and writing files).
    : ${SLURM_CPUS_PER_TASK:=2}
    procs=$((SLURM_CPUS_PER_TASK - 1))
    julia --procs=$procs --project=. \
        scripts/thesis/gencondsets.jl --jobid={{jobid}} {{DX}} {{rcm}}


# Fetch the latest simulation results.
fetch:
    @# Make sure that we don't mess up existing files.
    chmod a-w -R data/sims
    @# Abuse my own root access for faster transfers.
    rsync -avh --rsync-path="sudo -u hoffmada rsync" ocadmin@oc222.informatik.uni-augsburg.de:{{remote_data_dir}}/sims/ data/sims
    @# Make sure that we don't mess up existing files.
    chmod a-w -R data/sims


# Push locally processed data to Slurm cluster.
push:
    @# Create dir if it does not exist yet.
    ssh ocadmin@oc222.informatik.uni-augsburg.de sudo -u hoffmada mkdir -p {{remote_data_dir}}/sims_pro/
    @# Make sure that we don't mess up existing files.
    ssh ocadmin@oc222.informatik.uni-augsburg.de sudo -u hoffmada chmod a-w -R {{remote_data_dir}}/sims_pro/
    @# Abuse my own root access for faster transfers.
    rsync -avh --rsync-path="sudo -u hoffmada rsync" data/sims_pro/ ocadmin@oc222.informatik.uni-augsburg.de:{{remote_data_dir}}/sims_pro/
    @# Make sure that we don't mess up existing files.
    ssh ocadmin@oc222.informatik.uni-augsburg.de sudo -u hoffmada chmod a-w -R {{remote_data_dir}}/sims_pro/
