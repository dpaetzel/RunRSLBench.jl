using Comonicon

include("_computemaebounds.jl")

"""
# Args

- `idxdgp`: For which of the DGPs to compute MAE bounds.
"""
@main function computemaebounds(idxdgp::Int)
    _computemaebounds(idxdgp)

    return 0
end
