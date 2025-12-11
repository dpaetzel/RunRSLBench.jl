using Comonicon

include("_runfinals.jl")

@main function runfinals(
    alg::String,
    variant::String,
    idx_dgp::Int;
    nreps::Int,
    name_run::String="",
    largerN::Bool=false,
    nomlflow::Bool=false,
)
    _runfinals(idx_dgp, alg, variant; name_run, nreps, nomlflow, largerN)
    return nothing
end
