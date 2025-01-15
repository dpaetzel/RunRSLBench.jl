module SklearnDT

include("SklearnDT/Utils.jl")

using Accessors
using MLJModelInterface: MLJModelInterface
const MMI = MLJModelInterface
using PyCall
using Random
using Tables

export DTRegressor, DTResult

const PYDT = PyNULL()

function __init__()
    copy!(PYDT, pyimport("sklearn.tree")["DecisionTreeRegressor"])
    return nothing
end

struct DTResult
    pymodel_unpruned::PyObject
    pymodel_pruned::PyObject
end

# Defines the XCSF struct, a clean! method and a keyword constructor.
MMI.@mlj_model mutable struct DTRegressor <: MMI.Deterministic
    # RNG.
    rng::Union{AbstractRNG,Integer} = Random.GLOBAL_RNG
    # TODO Add parameters
    criterion::String = "squared_error"::(
        _ in ("squared_error", "friedman_mse", "absolute_error", "poisson")
    )
    splitter::String = "best"::(_ in ("best", "random"))
    max_depth::Union{Nothing,Int} = nothing::(isnothing(_) || _ >= 0)
    min_samples_split::Union{Int,<:AbstractFloat} = 2::(_ >= 0)
    min_samples_leaf::Union{Int,<:AbstractFloat} = 1::(_ >= 0)
    min_weight_fraction_leaf::AbstractFloat = 0.0::(_ >= 0.0)
    max_features::Union{Real,Nothing,String} = nothing::(
        isnothing(_) || (_ isa Real && _ >= 0) || _ in ("sqrt", "log2")
    )
    max_leaf_nodes::Union{Nothing,Int} = nothing::(isnothing(_) || _ > 0)
    # Not sure whether to restrict the domain of this HP.
    min_impurity_decrease::AbstractFloat = 0.0
    ccp_alpha::AbstractFloat = 0.0::(_ >= 0.0)
    # I don't use that.
    # monotonic_cst=None
end

# https://github.com/JuliaAI/DecisionTree.jl/blob/8d565b562887f081c5076496b610dbea4c56dca9/src/DecisionTree.jl#L158
mkrng(rng::Random.AbstractRNG) = rng
mkrng(seed::T) where {T<:Integer} = Random.Xoshiro(seed)

function MMI.fit(model::DTRegressor, verbosity, X, y)
    Xmat = Tables.matrix(X)
    N, DX = size(Xmat)

    params = NamedTuple([
        pn => getproperty(model, pn) for pn in propertynames(model)
    ])
    # Random state gets special treatment.
    params = @delete params.rng
    # Pruning is done manually to keep the unpruned tree.
    params = @delete params.ccp_alpha
    pymodel_unpruned = PYDT(;
        # Since I'm not sure right now how RNGs interact from Julia to Python/C,
        # we'll simply use a seed here. This is the range of allowed NumPy
        # legacy RNG seeds.
        random_state=rand(mkrng(model.rng), 0:(2^32 - 1)),
        params...,
    )
    pymodel_unpruned.fit(Xmat, y)

    # Copy and manually prune so that we can keep the unpruned tree.
    if model.ccp_alpha != 0
        pymodel_pruned = deepcopy(pymodel_unpruned)
        pymodel_pruned.ccp_alpha = model.ccp_alpha
        pymodel_pruned._prune_tree()
    else
        pymodel_pruned = missing
    end

    fitresult = DTResult(pymodel_unpruned, pymodel_pruned)
    cache = nothing
    report = (;)
    # report = NamedTuple([Symbol(k) => v for (k, v) in model_.get_metrics()])
    # report = merge(report, (; n_iter=report.trials[end]))

    return fitresult, cache, report
end

function MMI.predict(model::DTRegressor, fitresult, Xnew; unpruned=false)
    Xnewmat = Tables.matrix(Xnew)
    yhat = if unpruned || isnothing(fitresult.pymodel_pruned)
        fitresult.pymodel_unpruned.predict(Xnewmat)
    else
        fitresult.pymodel_pruned.predict(Xnewmat)
    end
    return vec(yhat)
end

MMI.input_scitype(::Type{<:DTRegressor}) = MMI.Table(MMI.Continuous)
MMI.target_scitype(::Type{<:DTRegressor}) = AbstractVector{MMI.Continuous}

MMI.fitted_params(model::DTRegressor, fitresult) = fitresult

# TODO If fully package, fill out remaining fields
# MMI.load_path(::Type{<:XCSFRegressor}) = ""
# MMI.package_name(::Type{<:XCSFRegressor}) = "Unknown"
# MMI.package_uuid(::Type{<:XCSFRegressor}) = "Unknown"
# MMI.package_url(::Type{<:XCSFRegressor}) = "unknown"
# MMI.is_pure_julia(::Type{<:XCSFRegressor}) = false
# MMI.package_license(::Type{<:XCSFRegressor}) = "unknown"

# Optional, to avoid redundant calculations when re-fitting machines associated with a model:
# MMI.update(model::XCSFRegressor, verbosity, old_fitresult, old_cache, X, y) =
#     MMI.fit(model, verbosity, X, y)

# Optional, to specify default hyperparameter ranges (for use in tuning).
# MMI.hyperparameter_ranges(XCSFRegressor) = (max_trials = (1, typemax(Int)))

# Optionally, to customized support for serialization of machines (see
# Serialization).
# MMI.save(filename, model::SomeModel, fitresult; kwargs...) = fitresult
# MMI.restore(filename, model::SomeModel, serializable_fitresult) -> serializable_fitresult

end
