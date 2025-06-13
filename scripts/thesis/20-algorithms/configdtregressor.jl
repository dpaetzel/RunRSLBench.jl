using RunRSLBench.SklearnDT

hpsfixed(::Type{DTRegressor}, variant, N; testonly=false) = (;
    # We use max_leaf_nodes instead of max_depth.
    max_depth=nothing,
    # Always consider all features.
    max_features=nothing,
    # Always use `"best"` splitter.
    splitter="best",
    # We don't use weights.
    min_weight_fraction_leaf=0.0,
)

function hpsvary(::Type{DTRegressor}, variant, hps_fixed, DX, N)
    # Range of allowed number of rules. Since scikit-learn's DT requires
    # `max_leaf_nodes` to be at least 2, `K_min` is at least 2 as well.
    K_min = 2
    # DTs are typically grown and then pruned, thus give a little bit more
    # leeway wrt to rule count.
    #
    # Note that the scikit-learn docs say “the tree construction algorithm
    # attempts to generate balanced trees, they will not always be balanced.”
    K_max = 128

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
            max_leaf_nodes=mkscale_discrete(K_min:K_max),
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
            ccp_alpha=mkscale_geo(0.0f0, 0.15f0),
        ),
    )
end

convergencescore(::DTRegressor, model, report; rate=nothing) = 1.0
