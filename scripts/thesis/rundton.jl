using Comonicon

include("_rundton.jl")

@main function rundton(alg::String, idx_dgp::Int=1; name_run::String="")
    doit(alg, idx_dgp; name_run=name_run)
    return nothing
end
