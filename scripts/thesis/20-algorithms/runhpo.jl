using Comonicon

include("_runhpo.jl")

@main function runhpo(
    alg::String,
    variant::String="default",
    idx_dgp::Int=1;
    name_run::String="",
    profile::Bool=false,
    nomlflow::Bool=false,
)
    _runhpo(idx_dgp, alg, variant; name_run, profile, nomlflow)
    return nothing
end
