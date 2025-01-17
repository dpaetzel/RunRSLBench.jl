using Comonicon

include("_rundton.jl")

@main function rundton(
    alg::String,
    variant::String="default",
    idx_dgp::Int=1;
    name_run::String="",
)
    doit(alg, variant, idx_dgp; name_run=name_run)
    return nothing
end
