# Codebase overview

The code for my dissertation consists of **four separate Julia projects**. Together they form a pipeline:

- RSLModels.jl is a library for interval-based rule sets for regression tasks: their representation, random sampling (used to generate DGPs), and dissimilarity metrics. It is used as a dependency for MGARegressors.jl and RunRSLBench.jl.
- MGARegressors.jl implements the genetic-algorithm rule-set regressor (called *MGARS* in the dissertation, and *MGA* in some parts of the code) that is one of the benchmarked algorithms.
- RunRSLBench.jl generates the learning tasks (synthetic ground-truth rule sets, i.e. DGPs, and data sampled from them) and applies MGARS, XCSF, and CART to them (hyperparameter optimization and final runs), logging everything to an MLflow tracking server.
- AnalyseRSLBench.jl pulls results from MLflow's Postgres database, fits Bayesian (Turing.jl) statistical models comparing the algorithms, produces the plots/tables of the final study's analysis.

Each package is its own git repository (separate history). RunRSLBench.jl holds the documentation for all four (this file and `Experiment workflow.md`). The four repositories should be cloned next to each other in one directory, since RunRSLBench.jl's `Manifest.toml` refers to RSLModels.jl and MGARegressors.jl by relative path (see the provenance caveats in `README.md`).

---

## `RSLModels.jl`

This Julia package implements interval-based regression rule sets: sets of axis-aligned interval rules, each with a local constant/linear model, that together form a piecewise model. It provides the functions to sample such rule sets randomly; RunRSLBench.jl uses them (`draw_intervals`, `draw_model`) to generate the dissertation's ground-truth data-generating processes (DGPs), see `scripts/thesis/10-dgps/` there. It also implements the dissimilarity/overlap metrics used to compare a learned rule set against the ground-truth DGP.

Key `src/` modules:
- `AbstractModels.jl` — abstract interface (`output`, `output_dist`, …) shared by all model types.
- `Parameters.jl` — default number of training examples per input dimension.
- `Intervals.jl` (+ `Intervals/Parameters.jl`) — interval/condition representation, functions to draw random intervals/condition sets.
- `LocalModels.jl` — local (per-rule) constant/regression models.
- `Models.jl` (+ `Models/Serialization.jl`, `mixing.jl`) — the composite rule-set `Model` type, its (de)serialization, and the mixing of the rules' local predictions.
- `Scores.jl` / `ScoresLiterate.jl` — the dissimilarity/overlap-rate measure between rule sets. `ScoresLiterate` follows the math in the text closely and is the one all experiments use. `Scores` is an unused copy of it with minor speed tweaks (2025-09).
- `Plots.jl` — plotting helpers (grids of plots by DGP parameters).
- `Utils.jl` — misc helpers (coverage/overlap statistics, moment fitting, …).
- `deprecated.jl`, `Transformers.jl`, `gentodisk.jl` — old/unused code paths, not part of the current pipeline.

`scripts/profiling/` holds the profiling scripts behind the 2025 speed tweaks. The rest of `scripts/` is deprecated: it holds an older task-generation pipeline (`genkdata.jl` → `selectgendataparams.jl` → `gendata.jl` → `drawdata.jl`; see the old README, `git show 534ffaa:README.md`) and exploratory scripts. The dissertation's tasks were not generated with it but by RunRSLBench.jl (see below).

## `MGARegressors.jl`

This Julia package implements **MGARS** (called MGA in parts of the code), the genetic-algorithm-based interval rule-set regressor that is one of the algorithms benchmarked in the dissertation. Exposes an `MLJModelInterface`-compatible model (`MGARegressor`) so it can be dropped into the standard MLJ.jl fit/predict workflow; depends on `RSLModels.jl` for the interval/model representation.

Key `src/` modules (roughly in pipeline order):
- `types.jl` — core genotype/phenotype types.
- `init.jl`, `initrejection.jl` — population initialization (including a rejection-sampling-based scheme).
- `select.jl` — selection operators (tournament, and a “length niching” operator).
- `recombine.jl` — crossover operators (spatial crossover, cut-and-splice).
- `mutate.jl` — mutation operators (structural add/remove, Gaussian mutation of bounds, bound copying).
- `repair.jl` — repair of individuals that no longer satisfy constraints (e.g. minimum matches per rule).
- `express.jl` — turns genotypes (sets of conditions) into phenotypes (prediction-ready rule sets).
- `deduplicate.jl` — genotype quantization/deduplication to keep the population diverse.
- `fitness.jl`, `weightedsumfitness.jl` — pluggable fitness schemes (`fitness.jl`: the `FitnessEvaluation` abstract type and some simple schemes; `weightedsumfitness.jl`: MAE + soft-capped rule-count-penalty weighted sum).
- `weightedsumsemhillfitness.jl` — unused fitness variant, not included by the package.
- `negaicfitness.jl` — legacy (corrected-AIC-based) fitness scheme, not used for the dissertation; only the legacy loops `ga_negaic.jl` and `ga_staged.jl` use it.
- `evaluate.jl` — parallel evaluation of a population.
- `ga.jl` — the main GA loop; the only one used for the dissertation's experiments.
- `ga_negaic.jl`, `ga_staged.jl` — legacy GA loops, not used for the dissertation. `ga_negaic.jl` (NegAIC fitness) was used for an earlier paper. `ga_staged.jl` is a staged variant that I did not have the time to finish and analyse properly.
- `strat.jl` — stratified train/test splitting helper.
- `utils.jl` — misc helpers.

`scripts/` contains performance/benchmarking and convergence-investigation scripts (`measure_performance.jl`, `profile_allocations.jl`, `convergence.jl`, …) used during development, not part of the experiment pipeline itself.

## `RunRSLBench.jl`

Julia package/scripts that **generates the learning tasks (data-generating processes and datasets)**, and **runs the actual benchmark experiments** to compare algorithms on those tasks, tracking every run via an MLflow tracking server.

Key `src/` modules:
- `Experiments.jl` — shared experiment infrastructure/imports (MLflow logging via `MLFlowUtils`, `DrWatson` for paths, etc.) and the task loaders (`getdgps`, `loaddgp`, `loaddatapaths`, `loadtrainingdata`, `hpo_dgps`). The JobIDs and Git commits hard-coded in these are updated by hand during `Experiment workflow.md`.
- `HPO.jl` — hyperparameter-optimization objective/domination/ranking helpers.
- `Plots.jl` — shared plotting helpers/theme for this package.
- `KNNDensities.jl` — a k-NN-based density-plotting recipe (visualization helper).
- `XCSF.jl` — MLJ wrapper around the Python **XCSF** learning classifier system (via `PyCall`). Also compacts the fitted population post hoc (`binsearchprune`; XCSF's built-in compaction is disabled): rules with low experience (below `fastprune_threshold_factor / beta`) are pruned, with a binary search for the largest pruning rate that does not worsen the training MAE. `predict` uses the pruned model by default.
- `SupRB.jl` — MLJ wrapper around the Python **SupRB** (Supervised Rule-Based learning) algorithm (via `PyCall`). An unused stub; SupRB is not part of the dissertation.
- `SklearnDT.jl` (+ `SklearnDT/Utils.jl`) — MLJ wrapper around scikit-learn decision trees (CART), used as a baseline.
- `RuleSupport.jl` — common interface over the different learners' APIs (MGARS, XCSF, CART, …); most importantly, converts each learner's rule sets into the RSLModels.jl rule-set form, so they can be compared to the ground-truth DGPs.
- `Utils.jl` — misc helpers (MLflow run search, Arrow artifact reading, Kendall's W, …).
- `Compaction.jl` / `CompactionGA.jl` — unused drafts of post-hoc rule-set compaction (dropping redundant rules), including a GA-based procedure (`compact_ga`). Not used by any experiment script.

`scripts/` is organized by purpose:
- **`scripts/thesis/`** — the scripts used for the dissertation's experiments. Which ones to run, and how: see `Experiment workflow.md`.
  - `10-dgps/` — generating the learning tasks (DGPs and datasets).
  - `20-algorithms/` — running the algorithms on the tasks (HPO and final runs).
  - `illustrations/` — scripts for some of the dissertation's illustrative figures.
  - `tests/` — ad-hoc test/investigation scripts.
- **`scripts/2024-gecco/`** and **`scripts/2024-iwerl/`** — self-contained scripts for the experiments behind two earlier conference papers (GECCO 2024, IWERL 2024); these predate and are superseded by `scripts/thesis/` but are kept as-is. How to run them, and where their published run data is: see each folder's `README.md`.
- `scripts/integrations/` — small standalone scripts checking integration with external tools (Optuna, scikit-learn, SupRB, imodels, FRBS, …).
- `scripts/slurm/` — an abandoned Slurm job-state check (it exits right away; the MLflow-based checks replaced it).
- `scripts/snippets/` — exploratory/helper scripts, not part of the main pipeline.

## `AnalyseRSLBench.jl`

Julia package/scripts that perform the **final statistical analysis** for the dissertation: pulling finished run data out of the MLflow/Postgres database, fitting Bayesian multilevel models (via `Turing.jl`) comparing the algorithms' performance across the generated tasks, and producing the final study's figures and tables. The figures on the DGPs and datasets, and the illustrations, come from RunRSLBench.jl's `scripts/thesis/` instead. Some code is intentionally copy-pasted from `RunRSLBench.jl` (and from MLFlowUtils.jl; noted in the code) to avoid a cross-package dependency across different Julia versions.

- `src/AnalyseRSLBench.jl` — the whole package is a single module: general settings and helpers (e.g. DrWatson saving directives), DB access (`loadruns`, `loadfinals`, direct Postgres queries against the MLflow database), data cleanup/joining of run metadata, and `sample_model`/`instantiate_model`/`condition_model` for fitting the Turing.jl statistical models.
- `scripts/sample_finals.*`, `scripts/analyse_finals.jl` (+ the `_*.jl` scripts it includes) — sampling the statistical models and the final analysis. How to run them: see the analysis part of `Experiment workflow.md`.
- `scripts/hgammaplot.jl`, `usedpriors.jl` — supporting/illustration scripts for the prior choice.
- `data/` — inputs copied over from RunRSLBench.jl (`finals.csv`, `hpo_dgps.jld2`; see `Experiment workflow.md`), the `loadfinals` cache, and MCMC chains. Not tracked in git; the files behind the reported results are in the data record (see RunRSLBench.jl's `README.md`).
- `plots/` — where the analysis scripts write the generated figures/tables (`.tex` snippets, `.pdf`). Not tracked in git.

---

## Shared infrastructure / external dependencies

- **Nix**: each of the four packages has its own `flake.nix`/`flake.lock` defining a reproducible dev shell (`nix develop --impure`) with the right Julia version and system dependencies.
- **Julia package manager**: each package has its own `Project.toml`/`Manifest.toml` (MGARegressors.jl's `Manifest.toml` is not tracked); `julia --project=. -e 'import Pkg; Pkg.instantiate()'` installs the pinned dependencies. Exceptions: in RunRSLBench.jl's `Manifest.toml`, RSLModels.jl and MGARegressors.jl are unpinned path dependencies, and four unregistered dependencies are pinned to GitHub repositories; `README.md` covers both.
- **Python interop (`PyCall`)**: `RunRSLBench.jl`'s `XCSF.jl` and `SupRB.jl` wrap external Python packages (XCSF, SupRB), and `SklearnDT.jl` wraps scikit-learn — a working Python environment with these installed is required for those algorithms. SupRB is not needed to reproduce the dissertation.
- **MLflow + PostgreSQL**: experiment tracking. `RunRSLBench.jl` logs runs to an MLflow tracking server backed by PostgreSQL; `AnalyseRSLBench.jl` queries that Postgres database directly (`LibPQ`).
- **Slurm**: many `.sbatch` files (in all packages but MGARegressors.jl) assume a Slurm HPC cluster for compute-heavy steps (task generation, HPO, final runs, MCMC sampling). These can in principle be adapted to run without Slurm (i.e. call the underlying `.jl` script directly).
