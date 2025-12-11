module RuleSupport

using DecisionTree
using Distributions
using JSON
using MGARegressors
using MLJ
using PyCall
using RSLModels.AbstractModels
using RSLModels.Intervals
using RSLModels.LocalModels
using RSLModels.Models
using RunRSLBench.SklearnDT
using RunRSLBench.SklearnDT.Utils
using RunRSLBench.SupRB
using RunRSLBench.XCSF
using RSLModels.ScoresLiterate
using Tables

DT = @load DecisionTreeRegressor pkg = DecisionTree verbosity = 0

export convergencescore, rules, inverse_transform_interval, rsmodel, history

"""
The rate of overall progress that has been made within the last `rate *
length(scores)` measurements given by `scores`: The absolute difference between
the final and the `rate * length(scores)`th from last score divided by the
difference between the largest and smallest scores ever recorded (i.e. the total
progress).

# Arguments

- `scores::AbstractVector`: The measurements to use to compute the convergence
  score.
- `rate::Real=0.2`: Rate in [0, 1] of total measurements to consider (rounded up
  and at least 1). `0.2` means that the 20% last scores are used.
"""
function convergencescore(scores::AbstractVector; rate=0.2)
    # How many scores to consider, at least 1.
    niter = max(ceil(Int, rate * length(scores)), 1)

    totalprogress = maximum(scores) - minimum(scores)

    # If no progress was made at all, the score is maximal.
    if totalprogress == 0
        return typemax(eltype(scores))
    else
        # `abs` is used here in case the `scores` is not monotonous (e.g. the
        # case for XCSF).
        return abs(scores[end] - scores[end - niter + 1]) / totalprogress
    end
end

convergencescore(fitresult, report; rate=nothing) = 1.0

function convergencescore(fitresult::GAResult, report; rate::Real=0.2)
    # Note that this score is obviously broken if fiteval=:WeightedSumRelative
    return convergencescore(
        [
            entry.value for
            entry in report.logs if entry.metric == :fitness_best
        ];
        rate=rate,
    )
end

"""
The rate of overall progress that has been made during the last `rate_iters *
n_iter` measurements.

Note that XCSF does not make a measurement in every iteration since each
iteration only considers a single datapoint.
"""
function convergencescore(fitresult::XCSFResult, report; rate::Real=0.2)
    # Note that the pruning step is not included here—and as of now *can not* be
    # by just changing this to pymodel_pruned because the internal metrics are
    # not recomputed. Would somehow have to run for the right amount of batches
    # (1 epoch?) with a frozen pop to include the pruning step as the final data
    # point.
    pymodel = fitresult.pymodel_unpruned

    scores = pymodel.get_metrics()["train"]
    return convergencescore(scores; rate=rate)
end

function convergencescore(model::SupRBResult, report; rate::Real=0.2)
    scores = model.pymodel.logger_.metrics_["elitist_fitness"]

    # The Dict uses Python indexing which starts at 0. Transform to a vector
    # sorted by keys.
    scores = get.(Ref(scores), 0:(length(scores) - 1), missing)

    return convergencescore(scores; rate=rate)
end

function inverse_transform_interval(interval::Intervals.Interval, xmin, xmax)
    # We'd have to convert stuff to the MLJ table format if we wanted to use
    # `inverse_transform` directly. I.e. convert `Intervals.Interval`'s bounds
    # etc. to be feature name–based.
    lbound = interval.lbound .* (xmax .- xmin) .+ xmin
    ubound = interval.ubound .* (xmax .- xmin) .+ xmin
    return Intervals.Interval(
        lbound,
        ubound;
        lopen=interval.lopen,
        uopen=interval.uopen,
    )
end

# Symbols used to keep track of where we went in the tree.
_leq_threshold = :<=
_gt_threshold = :>

function addrules!(out::Vector, node, featids, rels, thresholds, DX::Int)
    if node isa DecisionTree.Node
        featid = node.featid
        featval = node.featval

        featids_ = vcat(featids, featid)
        thresholds_ = vcat(thresholds, featval)

        addrules!(
            out,
            node.left,
            featids_,
            vcat(rels, _leq_threshold),
            thresholds_,
            DX,
        )
        addrules!(
            out,
            node.right,
            featids_,
            vcat(rels, _gt_threshold),
            thresholds_,
            DX,
        )
    else
        lowers, uppers = fill(-Inf, DX), fill(Inf, DX)

        for d in 1:DX
            idx = findall(d .== featids)
            rels_ = rels[idx]
            thresholds_ = thresholds[idx]

            if !any(rels_ .== _gt_threshold)
                lowers[d] = -Inf
            else
                lowers[d] = max(thresholds_[rels_ .== _gt_threshold]...)
            end

            if !any(rels_ .== _leq_threshold)
                uppers[d] = Inf
            else
                uppers[d] = min(thresholds_[rels_ .== _leq_threshold]...)
            end
        end

        push!(
            out,
            Intervals.Interval(
                lowers,
                uppers;
                # Note that this actually creates intervals that include `Inf`
                # which is non-standard in maths but I guess it does not matter
                # that much.
                lopen=trues(DX),
                uopen=falses(DX),
            ),
        )
    end
end

function rules(::Type{DT}, fitresult; xmin=nothing, xmax=nothing)
    # Note that `xmin` and `xmax` are not needed because `DTRegressor` doesn't
    # use an implicit default rule.

    tree = fitresult.tree
    feature_names = tree.info.featurenames
    out = Intervals.Interval[]
    # Check if tree is singular (i.e. consist of only a single leaf).
    if depth(fitresult.raw_tree) == 0
        addrules!(out, tree, [], [], [], length(feature_names))
    else
        # TODO Is this really the only other case to consider here?
        addrules!(out, tree.node, [], [], [], length(feature_names))
    end
    # Sanity check because I don't trust myself.
    if length(out) != length(fitresult.raw_tree)
        error(
            "Unexpected Mismatch between rule count $(length(out)) and " *
            "number of leaves $(length(fitresult.raw_tree))",
        )
    end
    # TODO Consider to also export predictions
    return (; intervals=out)
end

function _rules(
    ::Type{DTRegressor},
    fitresult;
    nnodesmax=nothing,
    xmin=0.0,
    xmax=1.0,
)
    # Note that `xmin` and `xmax` are only needed if `!isnothing(nnodesmax)`.

    # If feature names are not set in `fitresult`, use names with pattern
    # `feature_*`.
    feature_names = if :feature_names_in_ in propertynames(fitresult)
        fitresult.feature_names_in
    else
        ["feature_$(i)" for i in 1:(fitresult.n_features_in_)]
    end

    # I seem to have to copy this because I cannot change the Python object in
    # place.
    feature = copy(fitresult.tree_.feature)
    children_left = copy(fitresult.tree_.children_left)
    children_right = copy(fitresult.tree_.children_right)
    threshold = copy(fitresult.tree_.threshold)
    value = copy(fitresult.tree_.value)
    n_node_samples = copy(fitresult.tree_.n_node_samples)

    return _rules(;
        (;
            feature_names,
            feature,
            children_left,
            children_right,
            threshold,
            value,
            n_node_samples,
            nnodesmax,
            xmin,
            xmax,
        )...,
    )
end

function _rules(;
    feature_names,
    feature,
    children_left,
    children_right,
    threshold,
    value,
    n_node_samples,
    nnodesmax,
    xmin,
    xmax,
)
    # Input space dimensionality.
    dx = length(feature_names)

    # Fix Python vs. Julia indexing.
    #
    # Have to add 1 because while the Python Arrays (with start index 0) were
    # transformed to Julia Arrays (start index 1), the contents of the Python
    # Arrays still point to the wrong indices. But only for values >= 0 because
    # values below zero have special meaning (e.g. TREE_UNDEFINED) and don't
    # serve as indices.
    feature[feature .>= 0] .+= 1
    children_left[children_left .>= 0] .+= 1
    children_right[children_right .>= 0] .+= 1

    # Aggregate rules here.
    intervals = Intervals.Interval[]
    preds = []
    exps = []

    # If nnodesmax != nothing there may be some intervals that are restricted
    # away (i.e. siblings of intervals that are not restricted away) and we
    # log these here in case we need them sometime. They are all met by the
    # default rule.
    intervals_defaultrule = []

    # A stack of nodes that still need to be visited. Each is a tuple:
    #
    # - a node index `idx_node` (`feature[idx_node]` is e.g. the (index of the)
    #   feature that the split at `idx_node` refers to, `threshold[idx_node]` is
    #   the threshold for the split etc.)
    # - depth at which the node lies
    # - path to the node (a vector of node indices)
    # - for each element in the path the relation used (i.e. whether the path
    #   went left or right in the binary tree)
    local stack::Vector{Tuple{Int,Int,Vector{Int},Vector{Symbol}}} =
        [(1, 0, [], [])]

    nnodes = length(feature)
    if isnothing(nnodesmax)
        nnodesmax = nnodes
    end
    depths = fill(-1, nnodes)
    isleaf = falses(nnodes)
    while length(stack) > 0
        idx_node, depth, path, relspath = pop!(stack)

        # TODO Consider to check children_right and children_left for being -1
        # as well for consistency and not just for TREE_UNDEFINED
        depths[idx_node] = depth
        isleaf[idx_node] = feature[idx_node] == TREE_UNDEFINED

        if !isleaf[idx_node] && (
            children_left[idx_node] <= nnodesmax ||
            children_right[idx_node] <= nnodesmax
        )
            push!(
                stack,
                (
                    children_left[idx_node],
                    depth + 1,
                    vcat(path, idx_node),
                    vcat(relspath, _leq_threshold),
                ),
            )
            push!(
                stack,
                (
                    children_right[idx_node],
                    depth + 1,
                    vcat(path, idx_node),
                    vcat(relspath, _gt_threshold),
                ),
            )
        else # isleaf[idx_node] || …
            lowers = fill(-Inf, dx)
            uppers = fill(Inf, dx)

            # Go over all dimensions.
            for d in 1:dx
                # `idx_path` is a vector of indices into `path` and `relspath`
                # to pick out the nodes (and relations used) in the path that
                # split on the dimension `d`.
                idx_path = findall(==(d), feature[path])

                # Get for the currently considered dimension `d` from the path
                # we traversed up to the current node (which is a leaf) the
                # relations and thresholds involved.
                relspath_d = relspath[idx_path]
                thresholds_d = threshold[path[idx_path]]

                # Compute lower bounds.
                if !any(==(_gt_threshold), relspath_d)
                    # If no threshold below the data, set lower bound to
                    # negative infinity.
                    lowers[d] = -Inf
                else
                    # Otherwise, lower bound is the maximum of the thresholds
                    # that are associated with a `>` relation.
                    lowers[d] =
                        maximum(thresholds_d[relspath_d .== _gt_threshold])
                end

                # Compute upper bounds.
                if !any(==(_leq_threshold), relspath_d)
                    # If no threshold above the data, set to upper bound to
                    # positive infinity.
                    uppers[d] = Inf
                else
                    # Otherwise, upper bound is the minimum of the thresholds
                    # that are associated with a `<=` relation.
                    uppers[d] =
                        minimum(thresholds_d[relspath_d .== _leq_threshold])
                end
            end

            # Acc. to [the sklearn
            # docs](https://scikit-learn.org/stable/auto_examples/tree/plot_unveil_tree_structure.html#understanding-the-decision-tree-structure),
            # splits use `<=` (i.e. intervals are upper half-open).
            interval = Intervals.Interval(
                lowers,
                uppers;
                lopen=falses(dx),
                uopen=trues(dx),
            )

            # Only add conditions to `intervals` that are really in the set
            # (anything else is default rule territory).
            if idx_node <= nnodesmax
                push!(intervals, interval)
                push!(preds, value[idx_node])
                push!(exps, n_node_samples[idx_node])
            else
                push!(intervals_defaultrule, interval)
            end
        end # if !isleaf[idx_node]
    end # while

    return (; intervals, preds, exps)
end

# function rules(::Type{GARegressor}, fitted_params)
#     return (; intervals=fitted_params.fitresult.best.phenotype.conditions)
# end

function Base.convert(
    ::Type{Models.Model{T}},
    fitresult::PyObject;
    kwargs...,
) where {T<:Real}
    return error("Deprecated, use `rsmodel` instead")
end

"""
Transform the given `fitresult` to an `RSLModels.Models.Model`.
"""
function rsmodel end

function rsmodel(
    ::Type{T},
    fitresult::DTResult;
    unpruned=false,
    xmin::T,
    xmax::T,
    nnodesmax=nothing,
) where {T<:Real}
    pymodel = if unpruned
        fitresult.pymodel_unpruned
    elseif ismissing(fitresult.pymodel_pruned)
        @warn "Despite pruned model transformation requested transforming " *
              "unpruned model since pruned model is missing"
        fitresult.pymodel_unpruned
    else
        fitresult.pymodel_pruned
    end

    if nnodesmax == nothing || nnodesmax >= pymodel.tree_.node_count
        nnodesmax = pymodel.tree_.node_count
        add_defrule = false
    else # nnodesmax < pymodel.tree_.node_count
        # If this is a partial tree, add the implicit default rule that
        # captures all areas that are split but did not result in a rule.
        add_defrule = true
    end

    local rs =
        _rules(DTRegressor, pymodel; nnodesmax=nnodesmax, xmin=xmin, xmax=xmax)

    # New API requires DX to be given to `rsmodel` in case the rule set is empty
    # and thus does not contain any info on input space dimensionality (which is
    # required for adding a default rule).
    DX = fitresult.pymodel_unpruned.n_features_in_

    # Since non-default rules do not overlap in DT models, mixing coefficients
    # are only relevant if a default rule is added and even in that case they
    # only need to be magnitudes larger than the mixing coefficient of the
    # default rule.
    return rsmodel(
        T,
        rs.intervals,
        rs.preds,
        fill(one(T), length(rs.intervals));
        DX,
        add_defrule,
        xmin,
        xmax,
    )
end

"""
From the given condition set and predictions, build a `RSLModels.Models.Model`
with number type `T`. Assume a point-estimation model, i.e. *local models will
have variance 0.*

New API requires DX to be given to `rsmodel` in case the rule set is empty and
thus does not contain any info on input space dimensionality (which is
required for adding a default rule).
"""
function rsmodel(
    ::Type{T},
    condset::AbstractVector,
    preds::AbstractVector,
    coefsmix::AbstractVector;
    DX::Int,
    add_defrule::Bool,
    xmin::T=zero(T),
    xmax::T=one(T),
) where {T<:Real}
    # If `condset` is empty, it's difficult to get type information.
    if isempty(condset)
        condset = Vector{Intervals.Interval{T}}()
    end

    condset = convert.(Intervals.Interval{T}, condset)
    condset = clamp.(condset, xmin, xmax)
    coefsmix = convert.(T, coefsmix)
    means_lomo = convert.(T, preds)
    K = length(means_lomo)

    # Zero variance because uncertainty is not modelled.
    dists_lomo = Normal.(means_lomo, zero(T))

    lomos = ConstantModel{T}.(dists_lomo, coefsmix)

    if add_defrule
        allmatch =
            Intervals.maxgeneral(DX, T; isdefault=true, x_min=xmin, x_max=xmax)
        push!(condset, allmatch)
        # Assume that data is standardized and the default rule predicts the
        # data mean (which is 0 for standardized data).
        #
        # Note that the variance is set to 0 here; this corresponds to assuming
        # a point-estimation model.
        #
        # TODO Consider to improve this by taking mean of only the data that
        # the default rule makes predictions for (i.e. mean({y | (x, y), x
        # not matched by any non-default rule}))
        lomo_defrule = ConstantModel{T}(
            Normal(zero(T), zero(T)),
            nextfloat(zero(T));
            isdefault=true,
        )
        push!(lomos, lomo_defrule)
    end

    return Models.Model(condset, lomos; x_min=xmin, x_max=xmax)
end

function rsmodel(
    ::Type{T},
    fitresult::SupRBResult;
    xmin::T,
    xmax::T,
) where {T<:Real}
    return rsmodel(
        T,
        fitresult.pymodel.elitist_.pool,
        fitresult.pymodel.elitist_.genome;
        (; xmin, xmax)...,
    )
end

function rsmodel(
    ::Type{T},
    pool::Vector{PyObject},
    genome::AbstractVector{Bool};
    xmin::T,
    xmax::T,
) where {T<:Real}
    rules_suprb = pool[genome]
    # Sanity check, we currenty only support `OrderedBound` here
    if !startswith(string(rules_suprb[1].match), "PyObject OrderedBound(")
        throw(
            ArgumentError(
                "Can only extract rules if SupRBRegressor uses " *
                "`OrderedBound` conditions",
            ),
        )
    end
    # TODO This fails if the first individual is actually empty
    DX = length(rules_suprb[1].match.bounds[:, 1])

    # DummyRegressor stores its constant output in the `constant_` field.
    preds = [only(r.model.constant_) for r in rules_suprb]

    # The bounds are stored in a single NumPy array whose semantics (i.e. which
    # columns/row refers to which bound) we can read off the implementation of
    # `suprb.rule.matching.OrderedBound.volume_`.
    condset = [
        Intervals.Interval(
            r.match.bounds[:, 1],
            r.match.bounds[:, 2];
            # SupRB's `OrderedBound` uses fully closed intervals.
            lopen=falses(DX),
            uopen=falses(DX),
        ) for r in rules_suprb
    ]

    errors = [r.error_ for r in rules_suprb]
    exps = [r.experience_ for r in rules_suprb]
    # SupRB's `experience_calculation` can be ignored because that's only
    # relevant if experience capping is done or similar; we always use the
    # standard SupRB for now.
    coefsmix = (1 ./ errors) .* exps

    # Note that SupRB has an implicit default rule (i.e. 0 is predicted whenever
    # no other rule matches).
    model =
        rsmodel(T, condset, preds, coefsmix; DX, add_defrule=true, xmin, xmax)

    @assert length(model.conditions) == length(rules_suprb) + 1
    @assert count(x -> x.isdefault, model.local_models) == 1

    return model
end

function rsmodel(
    ::Type{T},
    fitresult::XCSFResult;
    xmin::T,
    xmax::T,
    unpruned=false,
) where {T<:Real}
    pymodel = if unpruned
        fitresult.pymodel_unpruned
    elseif ismissing(fitresult.pymodel_pruned) ||
           fitresult.pymodel_pruned == py"None"
        @warn "Despite pruned model transformation requested transforming " *
              "unpruned model since pruned model is missing"
        fitresult.pymodel_unpruned
    else
        fitresult.pymodel_pruned
    end

    # New API requires DX to be given to `rsmodel` in case the rule set is empty
    # and thus does not contain any info on input space dimensionality (which is
    # required for adding a default rule).
    DX = fitresult.pymodel_unpruned.get_params()["x_dim"]
    rules_ = XCSF.parsepop(pymodel)
    return rsmodel(T, rules_; DX, xmin, xmax)
end

function rsmodel(
    ::Type{T},
    rules::AbstractVector;
    # Required in case `rules==[]`.
    DX,
    xmin::T,
    xmax::T,
) where {T<:Real}
    if isempty(rules)
        return rsmodel(T, [], [], []; DX, add_defrule=true, xmin, xmax)
    end

    lowers = Vector{Vector{Float64}}(undef, length(rules))
    uppers = Vector{Vector{Float64}}(undef, length(rules))
    preds = Vector{Float64}(undef, length(rules))
    coefsmix = Vector{Float64}(undef, length(rules))

    for idx in eachindex(rules)
        rule = rules[idx]
        cond = rule["condition"]

        if cond["type"] == "hyperrectangle_csr"
            center = convert(Array, rule["condition"]["center"])
            spread = convert(Array, rule["condition"]["spread"])
            lower = center - spread
            upper = center + spread
        else
            error(
                "rsmodel only implemented for hyperrectangular CSR conditions",
            )
        end

        pred = only(rule["prediction"]["prediction"])

        lowers[idx] = lower
        uppers[idx] = upper
        preds[idx] = pred
        coefsmix[idx] = rule["fitness"]
    end

    DX = length(lowers[1])
    condset = collect(
        map(
            (l, u) -> Intervals.Interval(
                l,
                u;
                # Preen's implementation's center spread intervals are fully
                # closed.
                lopen=falses(DX),
                uopen=falses(DX),
            ),
            lowers,
            uppers,
        ),
    )

    return rsmodel(
        T,
        condset,
        preds,
        coefsmix;
        DX,
        add_defrule=true,
        (; xmin, xmax)...,
    )
end

rsmodel(fitresult; kwargs...) = rsmodel(Float64, fitresult; kwargs...)

function history(fitresult::DTResult, report, X, y, dgp; maxpoints=20)
    nnodesmaxmax = fitresult.pymodel_unpruned.tree_.node_count
    @warn "Consider to prune each intermediate tree as well"
    models = Models.Model[]
    for nnodesmax in 1:nnodesmaxmax
        push!(
            models,
            rsmodel(
                fitresult;
                unpruned=true,
                nnodesmax=nnodesmax,
                xmin=dgp.x_min,
                xmax=dgp.x_max,
            ),
        )
    end

    # Reduce resolution.
    models = models[select_indices(length(models), maxpoints)]

    return history(models, X, y, dgp)
end

function history(models::AbstractVector, X, y, dgp)
    disss = Vector{eltype(X)}(undef, length(models))
    maes = Vector{eltype(y)}(undef, length(models))
    rmses = Vector{eltype(y)}(undef, length(models))
    nrules = Vector{Int}(undef, length(models))
    for (idx, model) in enumerate(models)
        # Note that we duck type this; `X` may actually not be a table and then
        # this fails. Note further that `Tables.matrix(X)'` does not copy
        # anything and is thus really fast (other than `Tables.matrix(X;
        # transpose=true)`).
        ypred = output_mean(model, Tables.matrix(X)')
        maes[idx] = MLJ.mae(y, ypred)
        rmses[idx] = MLJ.rmse(y, ypred)

        disss[idx] = ScoresLiterate.dissim(
            dgp.conditions,
            model.conditions,
            Tables.matrix(X)',
        )
        nrules[idx] = length(model.conditions)
    end
    return (; diss=disss, mae=maes, rmse=rmses, nrules)
end

function history(models::AbstractDict, X, y, dgp)
    disss = Dict{keytype(models),eltype(X)}()
    maes = Dict{keytype(models),eltype(y)}()
    rmses = Dict{keytype(models),eltype(y)}()
    nrules = Dict{keytype(models),Int}()
    for (idx, model) in pairs(models)
        # Note that we duck type this; `X` may actually not be a table and then
        # this fails. Note further that `Tables.matrix(X)'` does not copy
        # anything and is thus really fast (other than `Tables.matrix(X;
        # transpose=true)`).
        ypred = output_mean(model, Tables.matrix(X)')
        maes[idx] = MLJ.mae(y, ypred)
        rmses[idx] = MLJ.rmse(y, ypred)

        disss[idx] = ScoresLiterate.dissim(
            dgp.conditions,
            model.conditions,
            Tables.matrix(X)',
        )
        nrules[idx] = length(model.conditions)
    end
    return (; diss=disss, mae=maes, rmse=rmses, nrules)
end

"""
    history(fitresult::XCSFResult, report, X, y, dgp)

Note that the pruning/compaction step is not included in the history, because
pruning does neither recompute internal metrics nor add snapshots.
"""
function history(fitresult::XCSFResult, report, X, y, dgp; maxpoints=20)
    pymodel = fitresult.pymodel_unpruned

    # Reduce resolution if necessary.
    keyz = sort(collect(keys(report.snapshots)))
    keyz = keyz[select_indices(length(keyz), maxpoints)]

    models = Dict([
        k => rsmodel(report.snapshots[k]; xmin=dgp.x_min, xmax=dgp.x_max)
        for k in keyz
    ])

    hstry = history(models, X, y, dgp)
    hstry = merge(
        hstry,
        [
            Symbol("internal.$key") =>
                Dict(pymodel.get_metrics()["trials"] .=> value) for
            (key, value) in pairs(
                filter(
                    # No need to log the `trials` field as its own metric, it
                    # just describes when the other measurements where made.
                    kv -> (kv.first != "trials"),
                    pymodel.get_metrics(),
                ),
            )
        ],
    )
    return hstry
end

function history(fitresult::SupRBResult, report, X, y, dgp; maxpoints=20)
    genomes = fitresult.pymodel.logger_.metrics_["elitist_genome"]

    # Earlier genomes are shorter, pad them with 0s at the end.
    size_pool = length(fitresult.pymodel.pool_)
    for key in keys(genomes)
        nmissing = max(0, size_pool - length(genomes[key]))
        genomes[key] = vcat(genomes[key], falses(nmissing))
    end

    error(
        "Resolution reduction is not yet implemented for SupRB, only " *
        "return up to maxpoints many history entries",
    )
    # Reduce resolution.
    # models = models[select_indices(length(models), maxpoints)]

    models = Dict([
        k => rsmodel(
            Float64,
            fitresult.pymodel.pool_,
            v;
            xmin=dgp.x_min,
            xmax=dgp.x_max,
        ) for (k, v) in genomes
    ])

    hstry = history(models, X, y, dgp)
    hstry = merge(
        hstry,
        [
            Symbol("internal.$key") =>
                fitresult.pymodel.logger_.metrics_[key] for key in
            ["elitist_fitness", "elitist_error", "elitist_complexity"]
        ],
    )

    return hstry
end

"""
Transforms a `Dict{Int,T}` to a `Vector{T}`, keeping the order defined by the
`Int` keys. SupRB's logging gives me such `Dict`s but I want `Vector`s.
"""
function _intdicttovec(dict)
    return [dict[k] for k in sort(collect(keys(dict)))]
end

"""
    rsmodel(::Type{T}, fitresult::GAResult{T}; xmin=nothing, xmax=nothing)

For now, this does not convert number types but assumes that the `fitresult`
already uses `T` as its underlying type. Also, `xmin` and `xmax` are ignored and
the ones of the `fitresult`s used.
"""
rsmodel(
    ::Type{T},
    fitresult::GAResult{T};
    xmin=nothing,
    xmax=nothing,
) where {T<:Real} = fitresult.best

rsmodel(fitresult::GAResult{T}; xmin=nothing, xmax=nothing) where {T<:Real} =
    fitresult.best

function history(fitresult::GAResult, report, X, y, dgp; maxpoints=20)
    # Reduce resolution.
    keyz = sort(collect(keys(report.bests)))
    keyz = keyz[select_indices(length(keyz), maxpoints)]

    models = Dict(k => report.bests[k].phenotype for k in keyz)
    hstry = history(models, X, y, dgp)

    internals = Dict{Symbol,Dict{Int,Float64}}()
    for row in report.logs
        get!(Dict{Int,Float64}, internals, row.metric)[row.iter] = row.value
    end
    # Reduce resolution for those as well.
    for metric in keys(internals)
        internals[metric] = Dict(k => internals[metric][k] for k in keyz)
    end

    hstry = merge(
        hstry,
        [Symbol("internal.$k") => internals[k] for k in keys(internals)],
    )

    return hstry
end

"""
Select `k` indices from `n` roughly equidistantly. Always include the first and
last index.
"""
select_indices(n, k=20) = unique(round.(Int, LinRange(1, n, k)))

end
