using Comonicon

include("_analyse_N.jl")

@main function main(; testonly::Bool=false)
    simulate(; testonly)

    return nothing
end
