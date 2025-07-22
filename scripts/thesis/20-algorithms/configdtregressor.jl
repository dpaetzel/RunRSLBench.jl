using RunRSLBench.SklearnDT

function hpsfixed(::Type{DTRegressor}, variant, N; testonly=false)
    criterion = if occursin("ae", variant)
        "absolute_error"
    elseif occursin("se", variant)
        "squared_error"
    else
        error("undefined DT variant $variant")
    end

    ext_postprocess_medianize = occursin("medianize", variant)
    if ext_postprocess_medianize
        @warn "medianization was used but probably shouldn't"
    end

    return (;
        # Be fair and use absolute error.
        # criterion="absolute_error",
        # Absolute error would be much fairer but the sklearn implementation is very
        # inefficient and would increase runtime to minutes or hours. Instead, we
        # fit using the `squared_error` criterion and in the end overwrite leaf
        # predictions (which are means after fitting) with medians.
        criterion=criterion,
        # We use max_leaf_nodes instead of max_depth.
        max_depth=nothing,
        # Always consider all features.
        max_features=nothing,
        # Always use `"best"` splitter.
        splitter="best",
        # We don't use weights.
        min_weight_fraction_leaf=0.0,
        ext_postprocess_medianize,
    )
end

function hpsvary(::Type{DTRegressor}, variant, hps_fixed, DX, N)
    # Range of allowed number of rules. Since scikit-learn's DT requires
    # `max_leaf_nodes` to be at least 2. I think (I actually know for a fact)
    # there will never be a decent tree with less than this many non-overlapping
    # rules.
    K_min = 5
    # Earlier, I had this comment and used K_max=128: DTs are typically grown
    # and then pruned, thus give a little bit more leeway wrt to rule count.
    #
    # However, I know that some of the learning tasks have many unique matching
    # patterns and thus I push this further up. I also increase the upper bound
    # on ccp_alpha to allow for more aggressive pruning.
    #
    # Note that the scikit-learn docs say “the tree construction algorithm
    # attempts to generate balanced trees, they will not always be balanced.”
    K_max = min(N, 8192)

    return (;
        # Additional stuff that may be helpful to keep track of but isn't
        # directly a model hyperparameter at the Julia level.
        info=(; K_min, K_max),
        # The actual hyperparameters.
        hps_vary=(;
            # min_samples_split::Int = 2::(_ ≥ 0)
            min_samples_split=Int ∘ round ∘
                              mkscale_geo(2, min(round(Int, 0.05 * N), 50)),
            # min_samples_leaf::Int = 1::(_ ≥ 0)
            min_samples_leaf=Int ∘ round ∘
                             mkscale_geo(1, min(round(Int, 0.05 * N), 50)),
            # Would love to do mkscale_minmax but then it uses Floats and not
            # Ints.
            max_leaf_nodes=Int ∘ round ∘ mkscale_geo(K_min, K_max),
            # The minimum amount of impurity a node has to have to possibly split
            # it?
            # min_impurity_decrease::Float64 = 0.0::(_ ≥ 0)
            # 1.0f0 seemed too high still (visual/manual inspection).
            #
            # Do not include 0 here, always perform some during-growth
            # regularization.
            min_impurity_decrease=mkscale_geo(1.0f-6, 0.5f0),
            # Pruning parameter. I checked a few trees using
            # `fitresult.cost_complexity_pruning_path(Tables.matrix(X), y)` and
            # values were typically rather low.
            #
            # Include 0 here (corresponding to “don't prune”).
            ccp_alpha=mkscale_geo(0.0f0, 0.3f0),
        ),
    )
end
