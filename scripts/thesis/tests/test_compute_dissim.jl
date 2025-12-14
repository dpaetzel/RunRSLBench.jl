using RSLModels.ScoresLiterate
using RunRSLBench.Experiments
using RSLModels.Models

df, _ = getdgps()

dgps = df.dgp

X = Dict(
    DX => rand(DX, Models.Ns_precomputed_small[DX]) for DX in [2, 5, 8, 11]
)

function doit(dgps, X)
    times = Dict()
    for dgp1 in dgps
        for dgp2 in dgps
            DX = dimensions(dgp1)
            if DX != dimensions(dgp2)
                continue
            end
            t = @timed ScoresLiterate.dissim(
                dgp1.conditions,
                dgp2.conditions,
                X[DX],
            )
            push!(get!(times, DX, []), t.time)
        end
    end
    return times
end

doit(dgps, X)

times = doit(dgps, X)

Dict(k => mean(times[k]) for k in keys(times))
Dict(k => length(times[k]) for k in keys(times))
Models.Ns_precomputed_small

"""
julia> Dict(k => mean(times[k]) for k in keys(times))
Dict{Int64, Float64} with 4 entries:
  5  => 0.00275414
  2  => 0.000276906
  11 => 0.01088
  8  => 0.00501871

julia> Dict(k => length(times[k]) for k in keys(times))
Dict{Int64, Int64} with 4 entries:
  5  => 1600
  2  => 1600
  11 => 1600
  8  => 1600

julia> Models.Ns_precomputed_small
Dict{Int64, Int64} with 4 entries:
  5  => 1720
  2  => 165
  11 => 2520
  8  => 2360
"""
