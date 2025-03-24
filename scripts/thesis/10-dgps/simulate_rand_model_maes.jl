using Comonicon
using DataFramesMeta
using Distributed
using Random

using RunRSLBench.Experiments

"""
# Args

- `idxstart`: Index of the first DGP group to perform the simulation for.
- `ngroups`: Number of DGP groups to perform the simulation for.
- `nworkers`: Number Julia workers to run in parallel (each worker gets assigned
  a group at any time).
"""
@main function main(idxstart::Int; ngroups::Int=10, nworkers::Int=5)
    @info "Adding $nworkers workers …"
    addprocs(nworkers)

    @info "⏳ Loading code onto workers …"
    @everywhere include((@__DIR__) * "/_rand_model_maes.jl")
    @info "✅ Loaded code onto workers."

    @sync @distributed for idxgroup in idxstart:(idxstart + ngroups - 1)
        # @info "Simulating random model performances for DGP group with " *
        #       "DX=$(key.DX), rcm=$(key.rate_coverage_min), K=$(key.K)"
        # simulategroup(Random.Xoshiro(seed), key, group, git_dgps)
        simulategroup(idxgroup)
    end
    return nothing
end
