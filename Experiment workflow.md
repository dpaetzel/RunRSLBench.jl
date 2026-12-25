# Current thesis workflow

These are my working notes that I created while running the dissertation experiments. They are kept largely as they were written (at the time of writing, they were written for future-me). Notation, naming, and style are inconsistent. The JobIDs, Git commits, and dates are the ones from the actual dissertation runs. Hostnames, user names and Slurm settings are specific to the University of Augsburg cluster and need adapting. Steps are listed in the order they were run.

Commands assume the project's dev shell (`nix develop --impure`) and the fish shell (e.g. `set …`, `(seq 1 24)`). `repl` (Julia REPL with `startup.jl` loaded), `j.` (Julia with `--project=.`), `ipython`, and `parallel` are provided by that dev shell (see `flake.nix`).

The prestudy, HPO, and finals runs (and the scripts that check, annotate, or analyse them) log to/read from an MLflow tracking server (backed by PostgreSQL) that they expect at `http://localhost:5000` (hard-coded; the Julia scripts use `5001` instead on the host `anaxagoras`). Setting up that server is not part of this repository.


## Run a pilot `gencondsets` sampling to get ranges for μₛ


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

**Expected result:** `data/10-dgps/gencondsets/gencondsets_jobid=…/` holds
- a `meta.toml` file with job metadata (random seed etc.),
- for each combination of `DX` and `rate_coverage_min` (thesis: 8 in total), one CSV file (or `.csv.part` if you aborted the job),
- a folder `condsets` containing one `.jls` per distinct condset; an aborted job may leave a few `.jls` files without a CSV line, other than that there are as many `.jls` files expected as there are lines in the CSV files.

## Run the actual `gencondsets` sampling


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

where 1337 is a self-chosen JobID and 730107 is the JobID of the pilot run (previous step).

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

**Expected result:** Analogous to the previous step, just without `.part` files since you should not have had to abort any jobs after setting the box parameters.

## Analyse condsets and complete the DGPs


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

**Expected result:** 

- The selected condsets as a CSV (one line per condset, plus header, thesis: 201 lines) at `Experiments.fpath_selection(jobid,seed,git) == "data/10-dgps/gendgps/selection/selection_<git,jobid,seed>.csv"` (output of `_analyse_gencondsets`, in addition to that: some plots under `plots/`).
- One DGP (as a `<seeddgp,shacondset>.jls` serialized file) per selected condset at `fpath_dgps(jobid,seedcs,seed,git) == "data/10-dgps/gendgps/dgps/dgps_<git,jobid,seed,seedcs>/"` (thesis: 200); in addition to that: some more plots under `plots/`.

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
set remote_admin admin  # a cluster user that may `sudo -u hoffmada`
ssh $remote_admin@oc-compute03.informatik.uni-augsburg.de sudo -u hoffmada mkdir -p $remote_data_dir/10-dgps/gencondsets/
ssh $remote_admin@oc-compute03.informatik.uni-augsburg.de sudo -u hoffmada mkdir -p $remote_data_dir/10-dgps/gendgps/
rsync -avh --progress --rsync-path="sudo -u hoffmada rsync" data/10-dgps/gencondsets/ $remote_admin@oc-compute03.informatik.uni-augsburg.de:$remote_data_dir/10-dgps/gencondsets
rsync -avh --progress --rsync-path="sudo -u hoffmada rsync" data/10-dgps/gendgps/ $remote_admin@oc-compute03.informatik.uni-augsburg.de:$remote_data_dir/10-dgps/gendgps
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

> [!note] The DGPs the thesis uses are the `.json` files in the `-dirty` folder, not the `.jls` files `gendgps` wrote on 2025-06-26. On 2025-08-01 I switched DGP serialization from Julia `Serialization` to JSON and converted the 200 existing DGPs with `scripts/migrate_jls_json.jl` from RSLModels.jl commit 8f91eea (branch `reserialize`, which isn't published). The script is reproduced below. The published RSLModels.jl reads these JSON files (`deserializemodel`). The `.jls` files are left next to them but aren't used.

```julia
using ProgressMeter
using Serialization
using RSLModels.Models

using JSON3

function doit()
    dgps_git = "032a46a878e22a27dc38926e9ad77c2f75bf8262-dirty"
    jobid = "730115"
    dir = "/home/david/5Code/RunRSLBench.jl/data/10-dgps/gendgps/dgps/dgps_git=$(dgps_git)_jobid=$(jobid)_seed=2_seedcs=1/"

    fnames = filter(fname -> endswith(fname, ".jls"), readdir(dir))
    @assert length(fnames) == 200
    @showprogress for fname in fnames
        path = "$dir/$fname"
        model = deserialize(path)

        outpath = chopsuffix(path, r"\.jls") * ".json"
        JSON3.write(outpath, model)

        # Paranoid me wants to check all the fields for whether they are
        # deserializable correctly.
        dict = JSON3.read(outpath)
        @assert dict.x_min == model.x_min
        @assert dict.x_max == model.x_max
        for (obj, cond) in zip(dict.conditions, model.conditions)
            @assert obj.lbound == cond.lbound
            @assert obj.ubound == cond.ubound
            @assert obj.lopen == cond.lopen
            @assert obj.uopen == cond.uopen
            @assert obj.isdefault == cond.isdefault
        end
        for (obj, lomo) in zip(dict.local_models, model.local_models)
            @assert obj.dist_out.μ == lomo.dist_out.μ
            @assert obj.dist_out.σ == lomo.dist_out.σ
            @assert obj.coef_mix == lomo.coef_mix
            @assert obj.isdefault == lomo.isdefault
        end
    end

    return nothing
end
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


> [!attention] The generated `.jls` file's name does not contain the JobID. Consider backing it up `cp data/10-dgps/analyse_N/analyse_N{,-JobID=730115}.jls`.

**Expected result:** A single file in `data/10-dgps/analyse_N/analyse_N.jls` that you backed up to `data/10-dgps/analyse_N/analyse_N-JobID=….jls`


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

**Expected result:** Some plots in `plots/` and tables in `fpath_table` (and a serialized dataframe in `fpath_choice_N`).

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

**Expected result:** Files (thesis: 2) in `fpath_nsamples_per_pattern(factor) == "data/10-dgps/analyse_N/nsamples_per_pattern_<factor>.arrow"`.

Copy the data to localhost:

```
rename .0.arrow .0.bak.arrow data/10-dgps/analyse_N/nsamples_per_pattern_factor=*.0.arrow
scp 'hoffmada@oc-appsrv01.informatik.uni-augsburg.de:/data/oc-compute03/hoffmada/Dissertation/RunRSLBench.jl/data/10-dgps/analyse_N/nsamples_per_pattern_factor=*.0.arrow' data/10-dgps/analyse_N/
```

Next analyse that:

```
julia> analyse_nsamples_per_pattern()
```

**Expected result:** Some plots in `plots/`.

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

**Expected result:**

- For each seed and name (thesis: `trainingdata_small`/`testdata_small`), a dataset in `fpath_dataset(name, dgp, dgpmeta, seed, git) == "data/10-dgps/datasets/<name,git,seeddgp,gitdgp,sha_condset,seed>.arrow"`. Thesis: Seeds differ between training and test data (100-102 for training vs. 1102-1104 for test).
- Precomputed standardizers for all the datasets, Julia-serialized to a single file `fpath_mach_stdz(dgpmeta,git) == "data/10-dgps/datasets/mach_stdz_<git,seeddgp,gitdgp,sha_condset>.jls"`
- A manifest of the dataset and standardizer files in `fpath_fpaths() == "data/10-dgps/datasets/fpaths_<git,seeddgp,gitdgp,sha_condset>.jls"`.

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

**Expected result:** MAE lowerbound estimates for the datasets the previous steps generated for each DGP. For each DGP in a single file `fpath_maelbounds(dgpmeta,git) == "data/10-dgps/datasets/maelbounds_<git,seeddgp,gitdgp,sha_condset>.toml"`.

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

### Prestudy analysis

#### Check whether everything is there

Make sure `scripts/thesis/20-algorithms/prestudy.csv` reflects what you want to include.

```
julia> includet("scripts/thesis/20-algorithms/checkprestudy.jl")
julia> doit(; reload=true)
```

#### Perform analysis

```
julia> includet("scripts/thesis/20-algorithms/analyse_prestudy.jl")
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

**Expected result:**

- Cache of the raw HPO run data in `data/20-algorithms/loadhpo/df.arrow` (without HPO objective values etc.), if it did not exist yet (or if `--reload` was passed).
- Cache of the HPO run data extended by HPO objectives etc. in `fpath_df = "data/20-algorithms/analyse_hpo/df.arrow"`; read instead of recomputing it, if it already exists (unless `--reload` is passed).
- Plots (if you answer `yes` to the interactive prompt).
- Top configs in `Experiments.fpath_dftop == "data/20-algorithms/analyse_hpo/dftopconfs.arrow"`.

> [!important]
> Copy the resulting arrow file to the server.
> ```
> scp data/20-algorithms/analyse_hpo/df{,topconfs}.arrow hoffmada@oc-appsrv01.informatik.uni-augsburg.de:Dissertation/RunRSLBench.jl/data/20-algorithms/analyse_hpo/
> ```

> [!note] The finals ran in two batches with two different top-config files, and both ship in the data record:
> - MGA and DT on 2025-12-14/15 with `data/20-algorithms/analyse_hpo/dftopconfs-all-good-but-XCSF-pruning-bug.arrow`;
> - XCSF on 2026-01-01, after the XCSF pruning bug was fixed and the HPO re-evaluated, with `data/20-algorithms/analyse_hpo/dftopconfs.arrow`.
> 
> In the old file only the XCSF rows are pre-fix. In the new file, the re-evaluation changed 67 of the 1,120 MGA/DT top configs. The configs the finals actually used are:
> ```julia
> using Arrow, DataFrames
> d = "data/20-algorithms/analyse_hpo"
> old = DataFrame(Arrow.Table("$d/dftopconfs-all-good-but-XCSF-pruning-bug.arrow"))
> new = DataFrame(Arrow.Table("$d/dftopconfs.arrow"))
> used = vcat(old[old."params.algorithm" .!= "XCSF", :],
>             new[new."params.algorithm" .== "XCSF", :]; cols=:union)
> ```
> Every finals run also logs its hyperparameters as `params.alg.*` in `AnalyseRSLBench.jl/data/20-algorithms/loadfinals/df.arrow`. Compared per algorithm variant × DGP, `used` matches them in all 1,760 cases.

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
srun --partition=cpu-prio --pty -w oc226 --mem-per-cpu=4000M --cpus-per-task=6 --time=4:00:00 fish
nix develop --impure --command fish
j. --threads=5 scripts/sample_finals.jl mae 100
```

The "100" at the end is the training data seed used during the final runs (the thesis only used one of the three training datasets that were generated per DGP).

**Expected result:**

- Group of independent chains (thesis: 4 chains) at `data/20-algorithms/sample_finals/chains_<label,config>.jld2` where config includes: seed, seedtrain, nsample, nchains, ensureminimum, altprior, gitcommit, randeffs, prior parameters.

In the thesis this was run for all of the three metrics (mae, nrules, d0), and once for each with altprior=true for the prior sensitivity check.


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

The CART AE vs. SE oracle-MAE ratios come from `scripts/_compare_algs.jl`,
which `analyse_finals.jl` does not `include`. Include it by hand after
`analyse_finals.jl` (it uses `_diagnostics` from `_checkmodelfit.jl`), then
run

```
include("scripts/_compare_algs.jl")
comparealgs(:mae)
```

The numbers are the quantiles it `@show`s. The posterior-predictive part
(`chn_pred`, stratified subsample `df_some`) isn't used for the reported ratio;
its result is cached under `data/20-algorithms/comparealgs/`.

The `if false` blocks at the end of `scripts/_analyse_d0_parts.jl` are
REPL code. Run them by hand after `include("scripts/analyse_finals.jl")`
and `df = loadfinals()`. The second block (`for n in 1:5`) is the source
of the footnote comparing training oracle MAE with MAE\* for small XCSF
models. I apologise for this; it was written as exploratory code and
never cleaned up.

The run-duration table and the total-compute figure come from
`scripts/thesis/20-algorithms/spotcheck.jl` in RunRSLBench.jl. It is a REPL
scratchpad, not a script to run top to bottom: load
`scripts/thesis/20-algorithms/analyse_hpo.jl` first (for `groupby_*`), then
evaluate the parts you need. The duration table was also run in
AnalyseRSLBench.jl on `loadfinals()`. The CPU-years figure (≈2.5) is
`Dates.value(sum(df.duration)) / 1000 / 60 / 60 / 24 / 365` evaluated on the
HPO `df`; that expression is not in any file.

### Prior sensitivity checks

By looking at whether wider priors change plots enough that interpretation would change.

Generate the wider-prior plots by:

```
analyse_coefs_altprior()
analyse_ranks_altprior()
analyse_dom(; altprior=true)
```
