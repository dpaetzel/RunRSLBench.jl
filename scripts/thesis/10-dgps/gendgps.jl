using Comonicon

include("_analyse_gencondsets.jl")
include("_gendgps.jl")

"""
Generate DGPs from the given Slurm job IDs.

# Args

- `jobids`: Comma-separated list of job IDs (e.g. "1234,3234").
"""
@main function gendgps(jobids::String)
    Ks = [1, 2, 4, 9, 20]
    seedcs = 1
    seed = 2
    plots = true

    jobids = String.(split(jobids, ","))

    git = _analyse_gencondsets(jobids, Ks; seed=seedcs, plots=plots)
    _gendgps(jobids; (; seedcs, seed, git, plots)...)

    return nothing
end
