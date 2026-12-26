# RunRSLBench.jl


Part of the code for my dissertation, *Synthetic Generative Rule Sets for the Principled Analysis of Rule Set Learning Algorithms*. This repository generates the synthetic learning tasks (ground-truth rule sets and datasets sampled from them) using [RSLModels.jl](https://github.com/dpaetzel/RSLModels.jl), runs the benchmark experiments on them (MGA, XCSF, and CART), including hyperparameter optimization, and logs everything to an MLflow tracking server.


It also serves as the documentation hub for all four repositories:

- [`CODEBASE_OVERVIEW.md`](CODEBASE_OVERVIEW.md): what the four repositories contain and how they fit together.
- [`Experiment workflow.md`](Experiment%20workflow.md): how the experiments were run.


The other three repositories:

- [RSLModels.jl](https://github.com/dpaetzel/RSLModels.jl): core data structures, rule set model sampling, and rule-set dissimilarity measure.
- [MGARegressors.jl](https://github.com/dpaetzel/MGARegressors.jl): the MGA regressor.
- [AnalyseRSLBench.jl](https://github.com/dpaetzel/AnalyseRSLBench.jl): statistical analysis, plots, and tables.


## Reproducing the dissertation's results

The two hub files describe the code and the workflow. This section lists what you need on top of them.


### Julia versions

The experiments (RunRSLBench.jl, RSLModels.jl, MGARegressors.jl) ran on Julia 1.10.4. The statistical evaluation (AnalyseRSLBench.jl) ran on Julia 1.11.7. Each repository's `flake.nix`/`flake.lock` and `Manifest.toml` pin everything else.


### Data record

The datasets, DGP specifications and intermediate results behind the reported results are archived on Zenodo: <https://doi.org/10.5281/zenodo.25632826>.

- The datasets are Apache Arrow files. The DGP specifications are JSONs.
- The `fpaths__…jls` and `mach_stdz__…jls` files next to the datasets are Julia `Serialization` files. They are loader metadata, not data: `loaddatapaths` and `loadstdz` deserialize them. If they ever fail to deserialize, they can be rebuilt from the Arrow files and the DGP JSONs.
- The data record also holds `git archive` tarballs of the four unregistered dependencies that `Manifest.toml` pins (FractionalStrat.jl, LandscapeSimple.jl, MLFlowUtils.jl, and the MLFlowClient.jl fork), in case their repositories disappear. Their names carry the `git-tree-sha1` from `Manifest.toml`. It also holds tarballs of the four of my own repositories that the Nix dev shells use as flake inputs (`xcsf`, which provides XCSF, plus `suprb`, `imodels`, and `overlays`), named after the commit `flake.lock` pins; they can replace a missing input via `nix develop --override-input`. The README in the data record's `dependency-tarballs/` folder explains both.


### Provenance caveats

Three things can be checked against the published artefacts but may not be regenerable exactly from the published code:

1. **DGP selection.** I generated the DGP selection from a working tree with uncommitted changes (`gitdgps = "032a46a8…-dirty"` in `src/Experiments.jl`). Use the DGP specifications in the data record instead of regenerating them.
2. **Posterior chains.** The three posterior chains reported in the dissertation (MAE, number of rules, d0) were sampled from AnalyseRSLBench.jl working trees with uncommitted changes (at commits `9c12a3f7`, `e4d6dbd` and `9596f4d`). I included the chains themselves in the data record, and the analyses read them from there.
3. **Revisions of RSLModels.jl and MGARegressors.jl.** Both are path dependencies (`Pkg.develop`) in `Manifest.toml`, so no revision is pinned. The experiments ran against RSLModels.jl's former `profiling` branch, which is now its published `main`. Use the published `main` of both.
