using Comonicon

include("_randomwalks.jl")

"""
Perform random walks on the set of DGPs specified by DX, rate_coverage_min and
K.

# Args

- `jobid`: Job ID to select condsets from for generating DGPs.
"""
@main function fromall(;
    nwalks=30,
    # DGP options
    idxdgps::Int=-1,
    DX=2,
    rate_coverage_min=0.8f0,
    K=2,
    # Data options
    minperrule=2,
    factor_Ntest=10,
    # Random walk options
    nsteps=149,
    p_rmadd=0.2f0,
    rate_std=0.05f0,
    reload::Bool=false,
    # Plotting options
    dontsmoothen::Bool=false,
)
    _fromall(;
        nwalks,
        idxdgps=idxdgps < 1 ? nothing : idxdgps,
        DX,
        rate_coverage_min,
        K,
        minperrule,
        factor_Ntest,
        nsteps,
        p_rmadd,
        rate_std,
        reload,
        smoothen=!dontsmoothen,
    )
    return nothing
end

# TODO Consider exposing frommedian and mutatesingle
