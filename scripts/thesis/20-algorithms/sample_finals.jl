using Comonicon

include("_sample_finals.jl")

@cast function mae(
    seedtrain::String;
    nsample::Int=1000,
    nchains::Int=4,
    obsmodel::String="gamma",
    randeffs::String="full",
)
    _sample_mae(
        seedtrain,
        nsample,
        nchains,
        Symbol(obsmodel),
        Symbol(randeffs),
    )

    return nothing
end

@main
