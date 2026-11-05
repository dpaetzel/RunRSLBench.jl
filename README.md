# RunRSLBench.jl


Part of the code for my dissertation, *Synthetic Generative Rule Sets for the Principled Analysis of Rule Set Learning Algorithms*. This repository runs the benchmark experiments (MGA, XCSF, and CART on the synthetic tasks from [RSLModels.jl](https://github.com/dpaetzel/RSLModels.jl)), including hyperparameter optimization, and logs everything to an MLflow tracking server.


It also serves as the documentation hub for all four repositories:

- [`CODEBASE_OVERVIEW.md`](CODEBASE_OVERVIEW.md): what the four repositories contain and how they fit together.
- [`Experiment workflow.md`](Experiment%20workflow.md): how the experiments were run.


The other three repositories:

- [RSLModels.jl](https://github.com/dpaetzel/RSLModels.jl): core data structures, task generation, and rule-set dissimilarity measure.
- [MGARegressors.jl](https://github.com/dpaetzel/MGARegressors.jl): the MGA regressor.
- [AnalyseRSLBench.jl](https://github.com/dpaetzel/AnalyseRSLBench.jl): statistical analysis, plots, and tables.
