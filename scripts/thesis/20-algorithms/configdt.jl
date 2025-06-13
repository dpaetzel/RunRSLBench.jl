DT = @load DecisionTreeRegressor pkg = DecisionTree verbosity = 0

hpsfixed(::Type{DT}, variant, N; testonly=false) = (;
    # DecisionTree.jl's pruning may not be sensible for regression trees.
    post_prune=false,
    # Always consider all features.
    # n_subfeatures::Int = 0::(_ ≥ -1)
    n_subfeatures=0,
)

function hpsvary(::Type{DT}, variant, hps_fixed, DX, N)
    if hps_fixed.post_prune
        @warn "`post_prune` activated, have to consider a sensible value " *
              "for merge_purity_threshold"
    end

    # Range of allowed number of rules.
    K_min = 1
    # DTs are typically grown and then pruned, thus give a little bit more
    # leeway wrt to rule count.
    #
    # Note that the scikit-learn docs say “the tree construction algorithm
    # attempts to generate balanced trees, they will not always be balanced.”
    # (and DecisionTree.jl seems to be a reimplementation of that?).
    K_max = 128
    max_depth_min = max(1, ceil(log2(K_min)))
    max_depth_max = max(max_depth_min + 1, ceil(log2(K_max)))

    return (;
        # Additional stuff that may be helpful to keep track of but isn't
        # directly a model hyperparameter at the Julia level.
        info=(; K_min, K_max),
        # The actual hyperparameters.
        hps_vary=(;
            # Would love to do mkscale_minmax but then it uses Floats and not Ints.
            max_depth=mkscale_discrete(max_depth_min:max_depth_max),
            # min_samples_leaf::Int = 5::(_ ≥ 0)
            min_samples_leaf=Int ∘ round ∘
                             mkscale_geo(2, round(Int, 0.05 * N)),
            # min_samples_split::Int = 2::(_ ≥ 2)
            min_samples_split=Int ∘ round ∘
                              mkscale_geo(2, round(Int, 0.05 * N)),
            # The minimum amount of impurity a node has to have to possibly split
            # it?
            # min_purity_increase::Float64 = 0.0::(_ ≥ 0)
            min_purity_increase=mkscale_geo(0.0f0, 2.0f0),
            # Used as 2nd argument to `prune_tree`. Merge leaves having combined
            # purity `>= merge_purity_threshold`.
            # merge_purity_threshold::Float64 = 1.0::(0 ≤ _ ≤ 1)
            merge_purity_threshold=mkscale_geo(0.0f0, 1.0f0),
            # feature_importance::Symbol = :impurity::(_ ∈ (:impurity, :split))
            # feature_importance => :impurity,
        ),
    )
end

convergencescore(::DT, fitresult, report; rate=nothing) = 1.0
