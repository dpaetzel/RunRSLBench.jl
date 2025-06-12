using Comonicon

include("_runprestudy.jl")

@main function runprestudy(
    alg::String,
    variant::String="default",
    idx_dgp::Int=1;
    name_run::String="",
)
    _runprestudy(idx_dgp, alg, variant; name_run)
    return nothing
end
