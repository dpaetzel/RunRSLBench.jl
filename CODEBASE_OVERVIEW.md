# Codebase overview

This directory holds the code for David Pätzel's dissertation. It consists of
**four independent Julia projects**, each its own package/repository, that
together form a pipeline:

```
RSLModels.jl  ──generates──▶  synthetic interval-rule regression tasks (DGPs)
     │
     │ (used as a dependency)
     ▼
MGARegressors.jl  ──implements──▶  the genetic-algorithm rule-set regressor
     │                              ("MGA") that is one of the benchmarked
     │                              algorithms
     ▼
RunRSLBench.jl  ──runs──▶  benchmark experiments: MGA, XCSF, SupRB and
     │                      decision trees (CART) on the generated tasks,
     │                      hyperparameter-optimizes them, logs everything to
     │                      an MLflow tracking server
     ▼
AnalyseRSLBench.jl  ──analyses──▶  pulls results from MLflow/Postgres,
                                    fits Bayesian (Turing.jl) statistical
                                    models comparing the algorithms, produces
                                    the plots/tables used in the dissertation
```

Each folder is its own git repository (separate remotes, separate history),
not a monorepo. There is currently no top-level README/LICENSE tying the four
together.

---

## `RSLModels.jl`

Julia package that defines and generates the **synthetic regression learning
tasks** used throughout the thesis: randomly-sampled sets of axis-aligned
interval "rules", each with a local constant/linear model, that together form
a piecewise data-generating process (DGP). Also implements the
**dissimilarity/overlap metrics** used to compare a learned rule set against
the ground-truth DGP.

Key `src/` modules:
- `AbstractModels.jl` — abstract interface (`output`, `output_dist`, …) shared by all model types.
- `Intervals.jl` (+ `Intervals/Parameters.jl`) — interval/condition representation, drawing random intervals/condition sets.
- `LocalModels.jl` — local (per-rule) constant/regression models.
- `Models.jl` (+ `Models/Serialization.jl`) — the composite rule-set `Model` type and its (de)serialization.
- `Scores.jl` / `ScoresLiterate.jl` — the dissimilarity/overlap-rate measure between rule sets (two implementations: a fast one and a "literate", closer-to-the-math one, kept in sync deliberately).
- `Plots.jl` — plotting helpers (grids of plots by DGP parameters).
- `Utils.jl` — misc helpers (coverage/overlap statistics, moment fitting, …).
- `Parameters.jl`, `gentodisk.jl`, `mixing.jl` — task-generation parameters and disk-backed (mmap) generation of large batches of tasks.
- `deprecated.jl`, `Transformers.jl` — old/unused code paths, not part of the current pipeline.

`scripts/` contains the actual **task-generation pipeline** (documented in
`RSLModels.jl/README.md`), run in this order:
1. `genkdata.jl` — sample raw hyperparameter-candidate data (optionally on Slurm, see `slurm/genkdata.sbatch`).
2. `selectgendataparams.jl` — derive the generator hyperparameters from that sample.
3. `gendata.jl` — actually generate the learning tasks (`.data.npz`, `.task.jls`, `.stats.jls` triples per task).
4. `drawdata.jl` — randomly select a final subset of tasks per parameter combination and emit a `fish` script to copy them out.

Other scripts (`chkoptparams.jl`, `computesims.jl`, `analyserunbest.jl`, …) are
described in the README as "older/possibly deprecated tools". Everything under
`scripts/old/`, `scripts/profiling/`, and files prefixed with `_` or suffixed
`_snippets` are exploratory/helper scripts, not part of the main pipeline.

`test/` has the package's unit tests (`intervals.jl`, `models.jl`, `scores.jl`, …).

## `MGARegressors.jl`

Julia package implementing **MGA**, the genetic-algorithm-based interval
rule-set regressor that is one of the algorithms benchmarked in the
dissertation. Exposes an `MLJModelInterface`-compatible model (`MGARegressor`)
so it can be dropped into the standard MLJ.jl fit/predict workflow; depends on
`RSLModels.jl` for the interval/model representation.

Key `src/` modules (roughly in pipeline order):
- `types.jl` — core genotype/phenotype types.
- `init.jl`, `initrejection.jl` — population initialization (including a rejection-sampling-based scheme).
- `select.jl` — selection operators (tournament, and a "length niching" operator).
- `recombine.jl` — crossover operators (spatial crossover, cut-and-splice).
- `mutate.jl` — mutation operators (structural add/remove, value "wiggle").
- `repair.jl` — repair of individuals that no longer satisfy constraints (e.g. minimum matches per rule).
- `express.jl` — turns genotypes into phenotypes/predictions.
- `deduplicate.jl` — genotype quantization/deduplication to keep the population diverse.
- `fitness.jl`, `negaicfitness.jl`, `weightedsumfitness.jl` — pluggable fitness schemes (corrected-AIC-based, and MAE + soft-capped rule-count-penalty weighted-sum).
- `evaluate.jl` — parallel evaluation of a population.
- `ga.jl`, `ga_staged.jl`, `ga_negaic.jl` — the main GA loops (a staged variant and a NegAIC-fitness variant).
- `strat.jl` — stratified train/test splitting helper.
- `utils.jl` — misc helpers.

`scripts/` contains performance/benchmarking and convergence-investigation
scripts (`measure_performance.jl`, `profile_allocations.jl`,
`convergence.jl`, …) used during development, not part of the experiment
pipeline itself. `test/runtests.jl` holds the unit tests.

## `RunRSLBench.jl`

Julia package/scripts that **run the actual benchmark experiments** comparing
algorithms on the tasks generated by `RSLModels.jl`, tracking every run via an
**MLflow** tracking server (backed by a Postgres database).

Key `src/` modules:
- `Experiments.jl` — shared experiment infrastructure/imports (MLflow logging via `MLFlowUtils`, `DrWatson` for paths, etc.).
- `HPO.jl` — hyperparameter-optimization objective/domination/ranking helpers.
- `Plots.jl` — shared plotting helpers/theme for this package.
- `KNNDensities.jl` — a k-NN-based density-plotting recipe (visualization helper).
- `XCSF.jl` — MLJ wrapper around the Python **XCSF** learning classifier system (via `PyCall`).
- `SupRB.jl` — MLJ wrapper around the Python **SupRB** (Supervised Rule-Based learning) algorithm (via `PyCall`).
- `SklearnDT.jl` (+ `SklearnDT/Utils.jl`) — MLJ wrapper around scikit-learn decision trees (CART), used as a baseline.
- `RuleSupport.jl` — glue code shared across the above rule-based/tree learners.
- `Compaction.jl` / `CompactionGA.jl` — post-hoc rule-set compaction (dropping redundant rules), including a GA-based compaction procedure.
- `Utils.jl` — misc helpers (MLflow run search, Arrow artifact reading, Kendall's W, …).

`config.toml` holds MLflow/Postgres DB credentials (now git-ignored, see
"Before publishing" below); `curl-mlflow` is a small `fish` script used to
query the local MLflow REST API directly (also git-ignored, contains the same
credential).

`scripts/` is organized by purpose:
- **`scripts/thesis/`** — the scripts actually used for the dissertation's experiments, in three stages:
  - `10-dgps/` — generating/analyzing the data-generating processes (task condition sets) used, e.g. `gendgps.jl`, `gencondsets.jl`, `genalldatasets.jl`, `analyse_N.jl`, plus matching `.sbatch` Slurm submission scripts.
  - `20-algorithms/` — running the benchmarked algorithms: `runprestudy.jl`/`.fish`/`.sbatch` (prestudy runs), `runhpo.jl` (hyperparameter optimization), `runfinals.jl` (final benchmark runs), plus `config*.jl` files configuring each algorithm's (MGA/XCSF/SupRB/DT) hyperparameter search space, and `analyse_*.jl` scripts for inspecting HPO/prestudy results. `finals.csv`/`HPO.csv`/`prestudy.csv` are small manifests of run configurations.
  - `illustrations/` and `tests/` — figure-generating scripts for thesis illustrations, and ad-hoc test/investigation scripts.
- **`scripts/2024-gecco/`** and **`scripts/2024-iwerl/`** — self-contained, documented (see each folder's `README.md`) scripts for the experiments behind two earlier conference papers (GECCO 2024, IWERL 2024); these predate and are superseded by `scripts/thesis/` but are kept as-is. Their READMEs describe the exact workflow (`run.jl runbest`/`optparams`, then `analyse.jl prep`/`graphs`) and point to the corresponding Zenodo records with published run data.
- `scripts/integrations/` — small standalone scripts checking integration with external tools (Optuna, scikit-learn, SupRB, imodels, FRBS, …).
- `scripts/slurm/` — Slurm state/helpers.
- `scripts/snippets/` — exploratory/helper scripts, not part of the main pipeline.

`test/runtests.jl` holds unit tests.

## `AnalyseRSLBench.jl`

Julia package/scripts that perform the **final statistical analysis** for the
dissertation: pulling finished run data out of the MLflow/Postgres database,
fitting Bayesian multilevel models (via `Turing.jl`) comparing the algorithms'
performance across the generated tasks, and producing the plots/tables used in
the thesis text. Some code is intentionally copy-pasted from
`RunRSLBench.jl` (noted in the module docstring) to avoid a cross-package
dependency across different Julia versions.

- `src/AnalyseRSLBench.jl` — the whole package is a single module: DB access (`loadruns`, `loadfinals`, direct Postgres queries against the `hoffmadamlflow` MLflow database), data cleanup/joining of run metadata, and `sample_model`/`instantiate_model`/`condition_model` for fitting the Turing.jl statistical models.
- `scripts/analyse_finals.jl` — the main entry point, `include`-ing the `_*.jl` helper scripts (`_sample_finals.jl`, `_config.jl`, `_checkmodelfit.jl`, `_analyse_coefs.jl`, `_analyse_ranks.jl`, `_analyse_d0_parts.jl`, `_analyse_dom.jl`, `_analyse_empirical.jl`) that make up the final analysis used in the dissertation.
- `scripts/sample_finals.jl`/`.fish`/`.sbatch` — draws MCMC samples from the statistical models (can be run on Slurm).
- `scripts/hgammaplot.jl`, `effsize.jl`, `usedpriors.jl`, `problem.jl`, `sim_inv_var_problem.jl` — supporting/illustration scripts for specific parts of the analysis (prior choice, effect sizes, a simulation study of an inverse-variance problem).
- `data/` — cached intermediate data (`finals.csv`, `hpo_dgps.jld2`, `dfmetr.jld2`) and MCMC output directories (`sample_finals/`, `analyse_finals/`).
- `plots/` — generated figures/tables (`.tex` snippets, `.pdf`) for the thesis; `plots-from-server/`, `data-from-server/` are copies pulled from the compute server.

---

## Shared infrastructure / external dependencies

- **Nix**: each of the four packages has its own `flake.nix`/`flake.lock` defining a reproducible dev shell (`nix develop --impure`) with the right Julia version and system dependencies.
- **Julia package manager**: each package has its own `Project.toml`/`Manifest.toml`; `julia --project=. -e 'import Pkg; Pkg.instantiate()'` installs pinned dependencies.
- **Python interop (`PyCall`)**: `RunRSLBench.jl`'s `XCSF.jl` and `SupRB.jl` wrap external Python packages (XCSF, SupRB), and `SklearnDT.jl` wraps scikit-learn — a working Python environment with these installed is required for those algorithms.
- **MLflow + PostgreSQL**: experiment tracking. `RunRSLBench.jl` logs runs to a locally-running MLflow tracking server; `AnalyseRSLBench.jl` reads results either via MLflow's REST API or by querying the backing Postgres database directly (faster for large numbers of runs). Reproducing the experiments requires standing up an MLflow server (and, for the direct-DB path, its Postgres backend) — no such server is included in this repo.
- **Slurm**: many `.sbatch` files across all four packages assume a Slurm HPC cluster for compute-heavy steps (task generation, HPO, final runs, MCMC sampling). These can in principle be adapted to run without Slurm (i.e. call the underlying `.jl` script directly).
- **Zenodo**: `scripts/2024-gecco/README.md` and `scripts/2024-iwerl/README.md` reference already-published run-data snapshots on Zenodo as an alternative to re-running the (expensive) experiments from scratch. `RSLModels.jl/CITATION.cff` references an earlier public release of that package (v0.2.0, also on Zenodo/GitHub).

---

## Notes for publication (not addressed by this document)

Things worth deciding on before/while publishing, not acted on here beyond
what's noted:

- `MGARegressors.jl` has no `LICENSE`/`COPYING` file, unlike the other three packages (`RSLModels.jl`: `LICENSE`; `RunRSLBench.jl`: `LICENSE`; `AnalyseRSLBench.jl`: `COPYING`).
- `RunRSLBench.jl/config.toml` and `RunRSLBench.jl/curl-mlflow` contained a plaintext MLflow/Postgres credential; both were untracked in git (never committed, confirmed via full-history search) and have now been added to `RunRSLBench.jl/.gitignore` so they can't be committed accidentally.
- `RSLModels.jl`, `MGARegressors.jl`, `RunRSLBench.jl` currently point at a private University of Augsburg GitLab remote; `AnalyseRSLBench.jl` already has a public GitHub remote (`dpaetzel/AnalyseRSLBench.jl`).
- Several directories are clearly local working copies of server output (`server_csv/`, `data-from-server/`, `plots-from-server/`, `plots-oc-compute03/`, `plots-remote/`) and profiling artifacts (`*.pb.gz` allocation profiles) — worth deciding whether these belong in the published repo, get pruned, or get replaced with a pointer to the Zenodo-hosted run data (as the 2024-gecco/2024-iwerl READMEs already do).
