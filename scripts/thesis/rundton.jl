using Comonicon

include("_rundton.jl")

@main function rundton(idx_dgp::Int=1; name_run::String="")
    doit(idx_dgp; name_run=name_run)
    return nothing
end
