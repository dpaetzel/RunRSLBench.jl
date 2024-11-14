using Comonicon

include("analyse_gencondsets.jl")
include("_gentasks.jl")

"""
Generate DGPs from the given Slurm job IDs.

# Args

- `jobids`: Comma-separated list of job IDs (e.g. "1234,3234").
"""
@main function gentasks(jobids::String)
    Ks = [1, 2, 4, 9, 20]
    seedcs = 1
    seed = 2
    plots = true

    jobids = String.(split(jobids, ","))

    git = analyse_gencondsets(jobids, Ks; seed=seedcs, plots=plots)
    _gentasks(jobids; (; seedcs, seed, git, plots)...)

    return nothing
end
