(formerly README.md of RunRSLBench.jl.)

Experiment runners and evaluation/plotting utilities for stuff based on
[RSLModels.jl](https://github.com/dpaetzel/RSLModels.jl).


Note that quite a lot of the code could be refactored heavily (e.g. duplication
reduced) but who has time for that right now.


These are mainly notes for future me.


## Current thesis workflow


### Run a pilot `gencondsets` sampling to get ranges for μₛ


Check that the `gencondsets` recipe in the `Justfile` does not contain the
`--boxfrom=…` parameter.

For each combination of `DX` and `rate_coverage_min`, run:

```
just gencondsets 2 0.8 1337
```

where 1337 is a self-chosen JobID.

Or, on a Slurm cluster, run

```
sbatch scripts/thesis/10-dgps/gencondsets.sbatch
```

and then fetch those results to localhost with

```
just fetch
```

You may abort these jobs if they run too long (but run them long enough to get
decent range estimates for the next step!). Their incomplete results can be used
to inform the next step.

You can also inspect their intermediate results/how far they are by `just fetch` and then (assuming some JobID)
```
just repl
julia> includet("scripts/thesis/10-dgps/_analyse_gencondsets.jl")
julia> _analyse_boxes("730107")
```


### Run the actual `gencondsets` sampling


If you have run a pilot `gencondsets` sampling, check that the `gencondsets`
recipe in the `Justfile` *does* contain the `--boxfrom=…` parameter and that
it's set to the JobID of the pilot. (I know, I know, I could have done this So
Much Better but since I'll probably be the only person in the history of the
universe to ever run this code, I abstained from investing more time into this
…)

Also, make sure that the JobID you refer to is available wherever you intend to
run the actual `gencondsets` sampling (copy the `data` folder if necessary).

Repeat the remaining steps from the `gencondsets` pilot, i.e.:

For each combination of `DX` and `rate_coverage_min`, run:

```
just gencondsets 2 0.8 1337 730107
```

where 1337 is a self-chosen JobID and 42 is the JobID of the pilot run (previous step).

Or, on a Slurm cluster, run

```
sbatch --export=ALL,PILOT=730107 scripts/thesis/10-dgps/gencondsets.sbatch
```

and then fetch those results to localhost with

```
just fetch
```

You can now compute speedup of the boxed approach by updating(!!) the `speedupbyboxes.jl` script with the JobIDs and completion estimates and then running
```
just repl
julia> includet("scripts/thesis/10-dgps/speedupbyboxes.jl")
julia> doit()
```

The completion estimates can be obtained by running for each of the incomplete jobs (should be only the last two for DX=14 usually)
```
cat data/10-dgps/gencondsets/gencondsets_jobid=729432/2025-06-12-12-39-02-738-IE4T-dgps-DX14-rcm0.5-seed31.csv.part | rg ',[0-9]*,' | rg -v ',30,' | sed -r "s/.*,([0-9]+),.*/\1/" | sort --numeric | uniq -c
```
and then checking for how many there are for the K=20 slot so far. If there are 20, then the job is completed roughly at 20% (K=20 takes by far the longest time). This approach to completion estimation is really ugly and not maintainable but for a run-it-once script I guess that's somehow OK.

### Analyse condsets and complete the DGPs


`gencondsets` only generated … well … condsets. You have to select a subset from
those and complete them to full DGPs.

> [!attention] Note that the pilot JobID is the second argument (because its optional)!

```
just gendgps 730115 730107
```

to analyse the sample and generate DGPs where the first number is a
`gencondsets` JobID that you want to select condsets from and the second
optional number refers to the pilot run from above (adding it plots the range of
μₛ values and the adjustment performed).


Then copy the just-generated files to the server. This is not automated yet due
to not getting it to work reliably (weird permission errors when combining SSH
and sudo/su on the remote).

Log in on the remote as hoffmada. Then

```
cd /data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/
find data/ -type f -perm /u=w,g=w,o=w -exec chmod a-w {} +
```

Then push the local files to the server.

```
set remote_data_dir "/data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/data"
ssh ocadmin@oc-compute03.informatik.uni-augsburg.de sudo -u hoffmada mkdir -p $remote_data_dir/10-dgps/gencondsets/
ssh ocadmin@oc-compute03.informatik.uni-augsburg.de sudo -u hoffmada mkdir -p $remote_data_dir/10-dgps/gendgps/
rsync -avh --progress --rsync-path="sudo -u hoffmada rsync" data/10-dgps/gencondsets/ ocadmin@oc-compute03.informatik.uni-augsburg.de:$remote_data_dir/10-dgps/gencondsets
rsync -avh --progress --rsync-path="sudo -u hoffmada rsync" data/10-dgps/gendgps/ ocadmin@oc-compute03.informatik.uni-augsburg.de:$remote_data_dir/10-dgps/gendgps
```

Then fix permissions just in case on the remote once more.

```
find data/ -type f -perm /u=w,g=w,o=w -exec chmod a-w {} +
```

> [!attention] Important: Now update JobID and git commit in `getdgps` in `Experiments.jl`; the Git commit is the current commit (or if you committed since running gendgps, check timestamps and filenames in `data/10-dgps/gendgps/selection/`).

Test whether DGPs can be loaded:
```
just repl
julia> using RunRSLBench.Experiments
julia> getdgps()
```

## Understanding sufficient data assumption and N

> [!note]
> `drawinputs` has a `small` option (default `true`, added 2025-10-15). It doesn't affect `analyse_N`: `small` only chooses the default `N` when none is passed. `analyse_N` (`simulate`) doesn't call `drawinputs`, `understandsampling` only uses `_sample_Xbig`, and `count_nsamples_per_pattern` passes `N` explicitly.

On the server, run

```
just analyse_N
```

or

```
sbatch scripts/thesis/10-dgps/analyse_N.sbatch
```


> [!attention] The generated `.jls` file's name does not contain the JobID. Consider backing it up `cp data/10-dgps/analyse_N/analyse_N{,_jobid=730123}.jls`.

Then, fetch the generated `.jls` file for further analysis.

``` fish
rsync -avh hoffmada@oc-appsrv01.informatik.uni-augsburg.de:/data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/data/10-dgps/analyse_N/ data/10-dgps/analyse_N
```

and

```
just repl
julia> includet("scripts/thesis/10-dgps/_analyse_N.jl")
julia> createplots()
```

> [!attention] At this point, you should update `Ns_precomputed_small` in `RSLModels.jl/src/Models.jl` (from the `maxK=10` table, `data/10-dgps/analyse_N/NbigN_maxK=10.tex`). You should then `]up RSLModels` in `RunRSLBench.jl` and `just setup` on remote machines to upgrade there, too.

To understand the undersampling strategy (some ugly plots), do

```
just repl
julia> includet("scripts/thesis/10-dgps/_analyse_N.jl")
julia> understandsampling(20)
```

where the 20 is the number of the DGP (right now only 2D DGPs are supported here
due to some 2D plots).

## Look at how many samples are hit when sampling

Run

```
srun --partition=cpu-prio --pty --exclude=oc-compute02 --mem=10GB --cpus-per-task=4 --time=4-00:00:00 fish
nix develop --impure --command fish
repl --threads=8
julia> includet("scripts/thesis/10-dgps/_analyse_N.jl")
julia> count_nsamples_per_pattern()
```

to generate the data for analysing how many samples are hit when sampling at the chosen dataset size (*make sure that Ns_precomputed_small* is set correctly in RSLModels.jl, see previous step).

Copy the data to localhost:

```
rename .0.arrow .0.bak.arrow data/10-dgps/analyse_N/nsamples_per_pattern_factor=*.0.arrow
scp 'hoffmada@oc-appsrv01.informatik.uni-augsburg.de:/data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/data/10-dgps/analyse_N/nsamples_per_pattern_factor=*.0.arrow' data/10-dgps/analyse_N/
```

Next analyse that:

```
julia> analyse_nsamples_per_pattern()
```

## Generate datasets

> [!note]
> `--notsmall` does not produce the large-size datasets. It only changes the file names: `gendatasets` is called without `small`, so the data is always drawn at the small sizes. I'm leaving this as it is on purpose, because the code is published exactly as it was used for the dissertation—bugs included.
>
> You don't need the large-size datasets to reproduce anything: no reported result rests on them, which is why they aren't in the data record either. They were only used in early runs, before I had to switch to the small sizes for runtime reasons (this is documented in the dissertation in Section 3.10).

This uses insights from the previous section to choose the number of data
points.


```
just genalldatasets 1234
```


or

```
sbatch scripts/thesis/10-dgps/genalldatasets.sbatch
```

- [x] This is currently running as JobID=737056 (2025-10-15 19:04)
- [x] [running:: true] Running as JobID=739265

**The remainder then uses these datasets.**

> [!attention] You will now have to **update the Git commit** in `loaddatapaths` in `Experiments.jl`.

Fetch the datasets to localhost as well:

```
rsync -avh hoffmada@oc-appsrv01.informatik.uni-augsburg.de:/data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/data/10-dgps/datasets/ data/10-dgps/datasets/
```

Check whether dataset loading works:

```
just repl
julia> using RunRSLBench.Experiments
julia> loadtrainingdata(loaddgp(1).dgpmeta)
julia> loadtrainingdata(loaddgp(160).dgpmeta)
```

## Analyse DGPs and datasets


``` fish
julia> includet("scripts/thesis/10-dgps/_analyse_dgps.jl")
julia> doit(; small=true)
```

## Compute lower bounds for MAE

Note that you can edit the sbatch file and replace `nothing` by a commit number to not redo work (check exact semantics first to find out which commit number you should provide, though).

```
sbatch scripts/thesis/10-dgps/computemaebounds.sbatch
```

- [x] [wait:: true] Running as 738084 on 2025-10-20
    - Somehow the 63-109 all hung in the flock call on c3
- [x] [running:: true] sbatch --array=63-109 scripts/thesis/10-dgps/computemaebounds.sbatch ⇒ 738535
- [x] [running:: true] computemaebounds JobID=739266

Fetch to localhost:

```
rsync -avh hoffmada@oc-compute03.informatik.uni-augsburg.de:/data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/data/10-dgps/datasets/ data/10-dgps/datasets/
```

## Prestudy

> [!note]
> The prestudy is not part of the dissertation's reported results (its data thus also isn't part of the data record). I nevertheless kept this as well as the prestudy analysis section so the prestudy scripts are explained.

Make sure to update `Models.Ns_precomputed_small` based on the dataset sizes that fell out of `analyse_N` above.

Make sure `scripts/thesis/20-algorithms/prestudy.csv` reflects what you want to include.

Run `runprestudy.fish` to start all jobs (if I don't run all jobs at once, I'm reordering prestudy.csv to have the ones I want to run at the top and then I simply Ctrl-C as soon as those were started).

If something breaks, you can always rerun (already-run will be skipped).

Annotate runs using

```
ipython scripts/thesis/20-algorithms/annotateruns.py
```

### Manual/sequential running during cluster downtime

``` fish
for i in (seq 1 24)
    just runprestudy DT "" $i NoSlurm-(date +"%Y-%m-%d-%H-%M")
end
```

or in parallel
```
set timestamp (date +%Y-%m-%d-%H-%M)
set variant "se"
mkdir -p logs
seq 1 24 | parallel --jobs 24 'just runprestudy DT '$variant' {} NoSlurm-'$timestamp'-'$variant' > output/runprestudy-NoSlurm-'$timestamp'-{}.out 2>&1'
```

## Prestudy analysis

### Check whether everything is there

Make sure `scripts/thesis/20-algorithms/prestudy.csv` reflects what you want to include.

```
julia> includet("scripts/thesis/20-algorithms/checkprestudy.jl")
julia> doit(; reload=true)
```

### Perform analysis

```
julia> includet("…/analyse_prestudy.jl")
julia> analyse("729623")
```

## HPO

Configure
```
vim scripts/thesis/20-algorithms/HPO.csv
```
and run
```
scripts/thesis/20-algorithms/runhpo.fish
```
and in another tmux shell
```
./watchslurm
```
to be notified about stuff on my phone.

If I don't run all jobs at once, I'm reordering HPO.csv to have the ones I want to run at the top and then I simply Ctrl-C as soon as those were started.

If something breaks, you can always rerun (already-run will be skipped).

Annotate runs using

```
ipython scripts/thesis/20-algorithms/annotateruns.py
```

After all have been run and annotated, do

```
julia --project=. scripts/thesis/20-algorithms/checkhpo.jl 
```

to check whether all runs that should be there are there (if you need reloadin', load that script into the REPL and run `doit(; reload=true)`).

Then, eval the HPO:

```
julia --project=. scripts/thesis/20-algorithms/analyse_hpo.jl 
```

> [!important]
> Copy the resulting arrow file to the server.
> ```
> scp data/20-algorithms/analyse_hpo/df{,topconfs}.arrow hoffmada@oc-appsrv01.informatik.uni-augsburg.de:Dissertation/RunRSLBench.jl/data/20-algorithms/analyse_hpo/
> ```

## Finals

Run the study.

```
scripts/thesis/20-algorithms/runfinals.fish 10
```

## Analysis of finals

The first step below runs in RunRSLBench.jl; everything from “Sampling the stat models” on runs in AnalyseRSLBench.jl (`cd AnalyseRSLBench.jl`, then `nix develop --impure`, Julia 1.11.7). The paths assume that the four repositories are cloned next to each other in one directory (see `CODEBASE_OVERVIEW.md`).

### Export DGPs used in RunRSLBench.jl and import to AnalyseRSLBench.jl

We want to sync the ordering of DGPs (just in case).

```
cd RunRSLBench.jl
repl --threads=8
using RunRSLBench.Experiments
using JLD2
save_object("hpo_dgps.jld2", hpo_dgps())
```

And copy that file to the `data/` directory of the AnalyseRSLBench.jl project. Also, copy the `finals.csv`:

```
cp hpo_dgps.jld2 ../AnalyseRSLBench.jl/data
cp scripts/thesis/20-algorithms/finals.csv ../AnalyseRSLBench.jl/data
```

### Sampling the stat models

Generate on the remote the DataFrame from the MLflow database:

```
repl --threads=4
using AnalyseRSLBench
df = loadfinals(; reload=true)
```

This caches the DataFrame as `data/20-algorithms/loadfinals/df.arrow`, which is in the data record. With that file in place, `loadfinals()` (without `reload`) reads it and needs no MLflow database.

Then, you may run the sampling for the MAE model (or use `scripts/sample_finals.sbatch`).

```
srun --partition=cpu-prio --pty -w oc226 --mem-per-cpu=4000M --cpus-per-task=6 --ti
me=4:00:00 fish
nix develop --impure --command fish
j. --threads=5 scripts/sample_finals.jl mae 100
```


### Analysis

Run this one on the server (needs pleeenty of RAM, it seems?)
```
includet("scripts/analyse_finals.jl")
checkmodelfit.([:mae, :nrules, :d0]; analysepredloc=true)
```

```
analyse_coefs.([:mae, :nrules, :d0])
```

Run this one on the server (needs pleeenty of RAM, it seems?)
```
analyse_ranks.([:mae, :nrules, :d0])
```

Run this one on the server (needs pleeenty of RAM, it seems?)
```
analyse_dom()
```

```
analyse_d0_parts()
```

### Run by hand (not called from `allanalyses()`)

The empirical-values table (`tab:Empirical`) comes from

```
_analyse_empirical()
```

which writes `plots/emp.tex`. The table was pasted into the manuscript by
hand.

The factors for the effect of K on the number of rules come from

```
analyse_sigma(:nrules)
```

It reads the reported `nrules` chain (via `_config`). The numbers are the
`@show` quantiles it prints before it stops on purpose at
`Main.@infiltrate; error("Infiltrated")`. `Main.@infiltrate` needs
Infiltrator.jl, which `startup.jl` loads (the dev shell's `repl` command
does this). The code after that stop never ran. Of the printed output, only the
two K factors (CART AE and MGA xc-mc) are reported; the `rcm` contrasts and the
CART sanity-check table are not.

### Prior sensitivity checks

By looking at whether wider priors change plots enough that interpretation would change.

Generate the wider-prior plots by:

```
analyse_coefs_altprior()
analyse_ranks_altprior()
analyse_dom(; altprior=true)
```
