using Comonicon

include("_analyse_gencondsets.jl")
include("_gendgps.jl")

"""
Generate DGPs from the given job ID.

# Args

- `jobid`: Job ID to select condsets from for generating DGPs.
"""
@main function gendgps(jobid::String)
    Ks = [1, 2, 4, 9, 20]
    seedcs = 1
    seed = 2
    plots = true

    git = _analyse_gencondsets(jobid, Ks; seed=seedcs, plots=plots)
    _gendgps(jobid; (; seedcs, seed, git, plots)...)

    return nothing
end
