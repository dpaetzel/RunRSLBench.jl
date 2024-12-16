module RuleSupport

using JSON
using RunRSLBench.XCSF
using RunRSLBench.SupRB
# using RSLModels.GARegressors
using DecisionTree
using MLJ
using PyCall
using RSLModels.Intervals
using RunRSLBench.SklearnDT
using RunRSLBench.SklearnDT.Utils

DT = @load DecisionTreeRegressor pkg = DecisionTree verbosity = 0

export rules, inverse_transform_interval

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

"""
    rules(type, fitresult)

Extract interval-based rules from the `fitresult` assuming that it was generated
by a model of type `type`.

The rules are returned in a named tuple containing at least the name `intervals`
for the rules' conditions.
"""
function rules end

function rules(::Type{XCSFRegressor}, fitresult; xmin=0.0, xmax=1.0)
    pyxcsf = fitresult
    return_condition = true
    return_action = true
    return_prediction = true
    json_pop = pyxcsf.json(return_condition, return_action, return_prediction)
    rules_ = JSON.parse(json_pop)["classifiers"]

    lowers = []
    uppers = []
    preds = []

    for rule in rules_
        cond = rule["condition"]

        if cond["type"] == "hyperrectangle_csr"
            center = convert(Array, rule["condition"]["center"])
            spread = convert(Array, rule["condition"]["spread"])
            lower = center - spread
            upper = center + spread
        else
            error("bounds_ only exists for hyperrectangular CSR conditions")
        end

        pred = rule["prediction"]["prediction"][1]

        push!(lowers, lower)
        push!(uppers, upper)
        push!(preds, pred)
    end

    DX = length(lowers[1])
    intervals = collect(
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

    # Manually add this XCSF implementation's implicit default rule.
    #
    # Note that similar to score(), if the match set is empty for a given
    # sample, the prediction will be set to zeros.
    push!(
        intervals,
        Intervals.Interval(
            fill(xmin, DX),
            fill(xmax, DX);
            lopen=falses(DX),
            uopen=falses(DX),
        ),
    )

    return (; intervals=intervals, predictions=preds)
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

function rules(::Type{DTRegressor}, fitresult; xmin=nothing, xmax=nothing)
    # Note that `xmin` and `xmax` are not needed because `DTRegressor` doesn't
    # use an implicit default rule.

    # If feature names are not set in `fitresult`, use names with pattern
    # `feature_*`.
    feature_names = if :feature_names_in_ in propertynames(fitresult)
        fitresult.feature_names_in
    else
        ["feature_$(i)" for i in 1:(fitresult.n_features_in_)]
    end

    # Input space dimensionality.
    dx = length(feature_names)

    # Aggregate rules here.
    intervals = []
    preds = []
    exps = []

    # Have to add 1 because while the Python Arrays (with start index 0) were
    # transformed to Julia Arrays (start index 1), the contents of the Python
    # Arrays still point to the wrong indices. But only for values >= 0 because
    # values below zero have special meaning (e.g. TREE_UNDEFINED) and don't
    # serve as indices.
    #
    # I seem to have to copy this because I cannot change the Python object in
    # place.
    feature = copy(fitresult.tree_.feature)
    children_left = copy(fitresult.tree_.children_left)
    children_right = copy(fitresult.tree_.children_right)
    feature[feature .>= 0] .+= 1
    children_left[children_left .>= 0] .+= 1
    children_right[children_right .>= 0] .+= 1

    # TODO Consider to check children_right and children_left for being -1
    # as well for consistency
    #
    # Check if a node is a leaf.
    is_leaf(node) = feature[node] == TREE_UNDEFINED

    leaves = Int[]
    function recurse(node, features, rels, thresholds, feature_names)
        if !is_leaf(node)
            features_ = vcat(features, feature_names[feature[node]])
            thresholds_ = vcat(thresholds, fitresult.tree_.threshold[node])

            recurse(
                children_left[node],
                features_,
                vcat(rels, _leq_threshold),
                thresholds_,
                feature_names,
            )
            recurse(
                children_right[node],
                features_,
                vcat(rels, _gt_threshold),
                thresholds_,
                feature_names,
            )
        else # is_leaf(node)
            push!(leaves, node)
            lowers = fill(-Inf, dx)
            uppers = fill(Inf, dx)

            # Go over all dimensions.
            for idx in 1:dx
                # Get feature name of current dimension.
                feature_name = feature_names[idx]

                # Get for the currently considered dimension from the path we
                # traversed up to the current node (which is a leaf) the
                # relations and thresholds involved.
                idx_levels = findall(==(feature_name), features)
                rels_ = rels[idx_levels]
                thresholds_ = thresholds[idx_levels]

                # Compute lower bounds.
                if !any(==(_gt_threshold), rels_)
                    # If no threshold below the data, set lower bound to
                    # negative infinity.
                    lowers[idx] = -Inf
                else
                    # Otherwise, lower bound is the maximum of the thresholds
                    # that are associated with a `>` relation.
                    lowers[idx] = maximum(thresholds_[rels_ .== _gt_threshold])
                end

                # Compute upper bounds.
                if !any(==(_leq_threshold), rels_)
                    # If no threshold above the data, set to upper bound to
                    # positive infinity.
                    uppers[idx] = Inf
                else
                    # Otherwise, upper bound is the minimum of the thresholds
                    # that are associated with a `<=` relation.
                    uppers[idx] =
                        minimum(thresholds_[rels_ .== _leq_threshold])
                end
            end

            push!(
                intervals,
                # Acc. to [the sklearn
                # docs](https://scikit-learn.org/stable/auto_examples/tree/plot_unveil_tree_structure.html#understanding-the-decision-tree-structure),
                # splits use `<=` (i.e. intervals are upper half-open).
                Intervals.Interval(
                    lowers,
                    uppers;
                    lopen=falses(dx),
                    uopen=trues(dx),
                ),
            )
            push!(preds, fitresult.tree_.value[node])
            push!(exps, fitresult.tree_.n_node_samples[node])
        end
    end

    recurse(1, [], [], [], feature_names)

    # Just to make sure, I'm a suspicious person.
    @assert length(leaves) == length(intervals)

    return (; intervals, preds, exps)
end

# function rules(::Type{GARegressor}, fitted_params)
#     return (; intervals=fitted_params.fitresult.best.phenotype.conditions)
# end

function rules(::Type{SupRBRegressor}, fitresult; xmin=0.0, xmax=1.0)
    rules_suprb = fitresult.elitist_.pool[fitresult.elitist_.genome]
    # Sanity check, we currenty only support `OrderedBound` here
    if !startswith(string(rules_suprb[1].match), "PyObject OrderedBound(")
        throw(
            ArgumentError(
                "Can only extract rules if SupRBRegressor uses " *
                "`OrderedBound` conditions",
            ),
        )
    end
    DX = length(rules_suprb[1].match.bounds[:, 1])
    # The bounds are stored in a single NumPy array whose semantics we can read
    # off the implementation of `suprb.rule.matching.OrderedBound.volume_`.
    intervals = [
        Intervals.Interval(
            r.match.bounds[:, 1],
            r.match.bounds[:, 2];
            # SupRB's `OrderedBound` uses fully closed intervals.
            lopen=falses(DX),
            uopen=falses(DX),
        ) for r in rules_suprb
    ]
    # DummyRegressor stores its only output in the `constant_` field.
    preds = [only(r.model.constant_) for r in rules_suprb]
    exps = [r.experience_ for r in rules_suprb]

    # Manually add SupRB's implicit default rule.
    #
    # Could use `fitresult.rule_generation_.init.bounds` but let's just hardcode
    # the default rule to [0, 1].
    push!(
        intervals,
        Intervals.Interval(
            fill(xmin, DX),
            fill(xmax, DX);
            lopen=falses(DX),
            uopen=falses(DX),
        ),
    )

    return (; intervals, preds, exps)
end

end
