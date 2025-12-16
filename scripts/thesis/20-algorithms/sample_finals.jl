using Comonicon

include("_sample_finals.jl")

@cast function mae(seedtrain::String; nsample::Int=1000, nchains::Int=4)
    _sample_mae(seedtrain, nsample, nchains)

    return nothing
end

@main
