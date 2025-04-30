using Comonicon

include("_runstudy.jl")

@cast function pre(
    alg::String,
    variant::String="default",
    idx_dgp::Int=1;
    name_run::String="",
)
    runprestudy(idx_dgp, alg, variant; name_run)
    return nothing
end

@cast function full(
    alg::String,
    variant::String="default",
    idx_dgp::Int=1;
    name_run::String="",
)
    # doit(alg, variant, idx_dgp; name_run=name_run)
    error("Not yet implemented, wait for prestudy")
    return nothing
end

@main
