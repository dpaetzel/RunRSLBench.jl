using Comonicon

include("_computemaebounds.jl")

"""
# Args

- `idxdgp`: For which of the DGPs to compute MAE bounds.
- `reusegit`: Git commit to reuse results from (if they exist) to avoid
  computing from scratch.
"""
@main function computemaebounds(idxdgp::Int, reusegit::String)
    _computemaebounds(
        idxdgp;
        reusegit=reusegit == "nothing" ? nothing : reusegit,
    )

    return 0
end
