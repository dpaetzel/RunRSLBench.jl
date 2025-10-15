using Random
using RSLModels.Intervals
using PyCall
using StatsBase
using Statistics

function doit()
    imodels = pyimport("imodels")

    rng = Random.Xoshiro(8418242141)
    N = 10000
    DX = 11
    X, y = rand(rng, N, DX), randn(rng, N)

    # `include_linear=false` is important to get this to fit the model form.
    model = imodels.RuleFitRegressor(;
        random_state=rand(rng, 0:(2^32 - 1)),
        include_linear=false,
    ).fit(
        X,
        y,
    )
    display(model.rules_)
    @show mean(abs.(model.predict(X) .- y))

    model.coef
    model.rules_[1]
    model.rules_[1].agg_dict
    return model
end

function doit2()
    imodels = pyimport("imodels")

    rng = Random.Xoshiro(8418242141)
    N = 10000
    DX = 11
    X, y = rand(rng, N, DX), randn(rng, N)

    # `include_linear=false` is important to get this to fit the model form.
    model =
        imodels.BoostedRulesRegressor(; random_state=rand(rng, 0:(2^32 - 1)))
    model.fit(X, y)
    Main.@infiltrate
    error("Infiltrated")
    # display(model.rules_)
    # @show mean(abs.(model.predict(X) .- y))

    # model.coef
    # model.rules_[1]
    # model.rules_[1].agg_dict
    return model
end

"""
Assumes that feature names are X{i} where {i} is dimensionality from 0 to DX.
"""
function _agg_dict_to_cond(agg_dict, DX; xmin=0.0, xmax=1.0)
    interval = Interval(fill(xmin, DX), fill(xmax, DX))
    for ((feature, compop), v) in pairs(agg_dict)
        # +1 because features index from 0 but Julia indexes from 1.
        d = parse(Int, feature[2:end]) + 1
        if compop == "<="
            interval.ubound[d] = parse(Float64, v)
        elseif compop == ">"
            interval.lbound[d] = parse(Float64, v)
            interval.lopen[d] = true
        else
            error("comparison operator handling not implemented: $compop")
        end
    end
    return interval
end

function _intervals(model; xmin=0.0, xmax=1.0)
    # Let's be safe.
    for name in model.feature_names_
        @assert startswith(name, 'X')
        @assert all(isdigit, @view name[2:end])
    end

    DX = length(model.feature_names_)
    return [
        _agg_dict_to_cond(r.agg_dict, DX; xmin, xmax) for r in model.rules_
    ]
end
