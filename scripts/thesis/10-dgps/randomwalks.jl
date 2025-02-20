using Comonicon

include("_randomwalks.jl")

"""
Perform random walks on the set of DGPs specified by DX, rate_coverage_min and
K.
"""
@main function walk(;
    jobid::Int=-1,
    nwalks::Int=30,
    idxdgps::Int=-1,
    reload::Bool=false,
)
    (; dflog, params) = getorwalk(;
        jobid,
        nwalks,
        reload,
        idxdgps=idxdgps < 1 ? nothing : idxdgps,
    )
    @show params
    return nothing
end

# TODO Consider exposing frommedian and mutatesingle
