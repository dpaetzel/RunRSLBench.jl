using Comonicon

include("_analyse_gencondsets.jl")
include("_gendgps.jl")

"""
Generate DGPs from the given job ID.

# Args

- `jobid`: Job ID to select condsets from for generating DGPs.

# Options

- `--jobidpilot`: Job ID of the pilot run based on which to perform the analysis
  of the μₛ range transform.
"""
@main function gendgps(jobid::String; jobidpilot::String="")
    Ks = [1, 2, 4, 9, 20]
    seedcs = 1
    seed = 2
    plots = true

    if jobidpilot != ""
        _analyse_boxes(jobidpilot, jobid; Ks)
    end
    git = _analyse_gencondsets(jobid, Ks; seed=seedcs, plots=plots)
    _gendgps(jobid; (; seedcs, seed, git, plots)...)

    return nothing
end
