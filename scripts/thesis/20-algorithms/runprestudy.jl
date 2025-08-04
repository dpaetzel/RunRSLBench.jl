using Comonicon

include("_runprestudy.jl")

@main function runprestudy(
    alg::String,
    variant::String="default",
    idx_dgp::Int=1;
    name_run::String="",
    profile::Bool=false,
    nomlflow::Bool=false,
)
    _runprestudy(idx_dgp, alg, variant; name_run, profile, nomlflow)
    return nothing
end
