module SklearnDT

include("SklearnDT/Utils.jl")

using Accessors
using MLJModelInterface: MLJModelInterface
const MMI = MLJModelInterface
using PyCall
using Random
using StatsBase
using Tables

export DTRegressor, DTResult

const PYDT = PyNULL()

function __init__()
    copy!(PYDT, pyimport("sklearn.tree")."DecisionTreeRegressor")
    return nothing
end

struct DTResult
    pymodel_unpruned::PyObject
    pymodel_pruned::PyObject
end

mutable struct DTRegressor <: MMI.Deterministic
    rng::Union{AbstractRNG,Integer}
    criterion::String
    splitter::String
    max_depth::Union{Nothing,Int}
    min_samples_split::Union{Int,AbstractFloat}
    min_samples_leaf::Union{Int,AbstractFloat}
    min_weight_fraction_leaf::AbstractFloat
    max_features::Union{Real,Nothing,String}
    max_leaf_nodes::Union{Nothing,Int}
    min_impurity_decrease::AbstractFloat
    ccp_alpha::AbstractFloat
    # I don't use that.
    # monotonic_cst=None
    ext_postprocess_medianize::Bool
    ext_rate_ccp_alpha::Union{Nothing,Real}
end

DTRegressor(;
    rng=Random.GLOBAL_RNG,
    criterion="squared_error",
    splitter="best",
    max_depth=nothing,
    min_samples_split=2,
    min_samples_leaf=1,
    min_weight_fraction_leaf=0.0,
    max_features=nothing,
    max_leaf_nodes=nothing,
    min_impurity_decrease=0.0,
    ccp_alpha=0.0,
    ext_postprocess_medianize=false,
    ext_rate_ccp_alpha=nothing,
) = DTRegressor(
    rng,
    criterion,
    splitter,
    max_depth,
    min_samples_split,
    min_samples_leaf,
    min_weight_fraction_leaf,
    max_features,
    max_leaf_nodes,
    min_impurity_decrease,
    ccp_alpha,
    ext_postprocess_medianize,
    ext_rate_ccp_alpha,
)

function clean!(model::DTRegressor)
    warning = ""

    if !(
        model.criterion in
        ("squared_error", "friedman_mse", "absolute_error", "poisson")
    )
        warning *=
            "Need criterion ∈ (squared_error, friedman_mse, " *
            "absolute_error, poisson). " *
            "Resetting criterion=\"squared_error\". "
        model.criterion = "squared_error"
    end

    if !(model.splitter in ("best", "random"))
        warning *=
            "Need splitter ∈ (best, random). " *
            "Resetting splitter=\"best\". "
        model.splitter = "best"
    end

    if !isnothing(model.max_depth) && model.max_depth < 0
        warning *=
            "Need max_depth ≥ 0 or nothing. " * "Resetting max_depth=nothing. "
        model.max_depth = nothing
    end

    if model.min_samples_leaf < 0
        warning *=
            "Need min_samples_leaf ≥ 0. " * "Resetting min_samples_leaf=1. "
        model.min_samples_leaf = 1
    end

    if model.min_samples_split < 2 * model.min_samples_leaf
        warning *=
            "Need min_samples_split ≥ 2 * min_samples_leaf. " *
            "Resetting min_samples_split=2 * min_samples_leaf. "
        model.min_samples_split = 2 * model.min_samples_leaf
    end

    if model.min_weight_fraction_leaf < 0.0
        warning *=
            "Need min_weight_fraction_leaf ≥ 0.0. " *
            "Resetting min_weight_fraction_leaf=0.0. "
        model.min_weight_fraction_leaf = 0.0
    end

    if !isnothing(model.max_features)
        if model.max_features isa Real && model.max_features < 0
            warning *=
                "Need max_features ≥ 0, nothing, \"sqrt\", or \"log2\". " *
                "Resetting max_features=nothing. "
            model.max_features = nothing
        elseif model.max_features isa String &&
               !(model.max_features in ("sqrt", "log2"))
            warning *=
                "Need max_features ∈ (\"sqrt\", \"log2\") when String. " *
                "Resetting max_features=nothing. "
            model.max_features = nothing
        end
    end

    if !isnothing(model.max_leaf_nodes) && model.max_leaf_nodes ≤ 0
        warning *=
            "Need max_leaf_nodes > 0 or nothing. " *
            "Resetting max_leaf_nodes=nothing. "
        model.max_leaf_nodes = nothing
    end

    if model.min_impurity_decrease < 0.0
        warning *=
            "Need min_impurity_decrease ≥ 0.0. " *
            "Resetting min_impurity_decrease=0.0. "
        model.min_impurity_decrease = 0.0
    end

    if model.ccp_alpha < 0.0
        warning *= "Need ccp_alpha ≥ 0.0. " * "Resetting ccp_alpha=0.0. "
        model.ccp_alpha = 0.0
    end

    if !isnothing(model.ext_rate_ccp_alpha) &&
       !(0 <= model.ext_rate_ccp_alpha <= 1)
        warning *=
            "Need ext_rate_ccp_alpha nothing or in [0, 1]. " *
            "Resetting ext_rate_ccp_alpha=nothing. "
        model.ext_rate_ccp_alpha = nothing
    end

    return warning
end

# https://github.com/JuliaAI/DecisionTree.jl/blob/8d565b562887f081c5076496b610dbea4c56dca9/src/DecisionTree.jl#L158
mkrng(rng::Random.AbstractRNG) = rng
mkrng(seed::T) where {T<:Integer} = Random.Xoshiro(seed)

function MMI.fit(model::DTRegressor, verbosity, X, y)
    Xmat = Tables.matrix(X)
    N, DX = size(Xmat)

    # I prefix parameters of customizations that go beyond the sklearn
    # implementation with `ext_`.
    params = NamedTuple([
        pn => getproperty(model, pn) for
        pn in propertynames(model) if !(startswith(string(pn), "ext_"))
    ])

    # Random state gets special treatment.
    params = @delete params.rng

    # Pruning is done manually to keep the unpruned tree.
    params = @delete params.ccp_alpha
    ccp_alpha = model.ccp_alpha

    if !isnothing(model.ext_rate_ccp_alpha)
        # Build a DT with default (very permissive wrt growing) parameters.
        pymodel_scout =
            PYDT(; random_state=rand(mkrng(model.rng), 0:(2^32 - 1)))
        path = pymodel_scout.cost_complexity_pruning_path(Matrix(X), y)
        ccp_alphas, impurities = path["ccp_alphas"], path["impurities"]
        # The returned `ccp_alphas` array is increasing; its last value is the
        # `ccp_alpha` that collapses the tree to a single node. Use this as an
        # upper bound for sensible `ccp_alpha` on this dataset.
        #
        # Protect against numerical issues.
        if model.ext_rate_ccp_alpha >= 1.0
            ccp_alpha = maximum(ccp_alphas) + 1.0
        elseif model.ext_rate_ccp_alpha <= 0.0
            ccp_alpha = 0.0
        else
            ccp_alpha =
                minimum(ccp_alphas) +
                model.ext_rate_ccp_alpha *
                (maximum(ccp_alphas) - minimum(ccp_alphas))
        end
    end

    pymodel_unpruned = PYDT(;
        # Since I'm not sure right now how RNGs interact from Julia to Python/C,
        # we'll simply use a seed here. This is the range of allowed NumPy
        # legacy RNG seeds.
        random_state=rand(mkrng(model.rng), 0:(2^32 - 1)),
        params...,
    )

    pymodel_unpruned.fit(Xmat, y)

    # Copy and manually prune so that we can keep the unpruned tree.
    pymodel_pruned = deepcopy(pymodel_unpruned)
    if ccp_alpha != 0
        pymodel_pruned.ccp_alpha = ccp_alpha
        pymodel_pruned._prune_tree()
    end

    # Apply medianization after pruning, if at all.
    if model.ext_postprocess_medianize
        # Properly-scaled threshold used when deciding whether to swap means in
        # leafs for medians. Note that `mad` implicitly has `normalize=true` and
        # thus assumes a normal `y` but even if `y` is not normal this still
        # yields a somewhat sensible scale to calibrate differences in MAE.
        tau = 0.03 * mad(y)

        count = 0

        for pymodel in [pymodel_unpruned, pymodel_pruned]
            # Where each training example landed. Note that this returns Python
            # indices and in order to properly index within Julia indices need
            # to be shifted by 1.
            leaf_id = pymodel.apply(Xmat) .+ 1
            # Go over all leafs.
            for node in unique(leaf_id)
                # Rows that fall in that leaf.
                idx = leaf_id .== node
                # Much faster than median computation would be during fitting;
                # y[idx] is tiny.
                med = median(view(y, idx))
                # @show med
                # @show mean(y[idx])
                # @show pymodel.predict(Xmat[idx, :])
                # @show pymodel.tree_.value[node]
                μ = mean(view(y, idx))
                gain =
                    mean(abs.(view(y, idx) .- μ)) -
                    mean(abs.(view(y, idx) .- med))
                # @show tau gain
                # e.g. tau = 0.02 * global σ
                if gain > tau
                    # Overwrite in-place.
                    pymodel.tree_.value[node, 1, 1] = med
                    count += 1
                end
                # @info "Replaced mean by median $count times"
            end
        end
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
    yhat = if unpruned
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
