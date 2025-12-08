using RunRSLBench.SklearnDT

function hpsfixed(::Type{DTRegressor}, variant, N, DX; testonly=false)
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
    # Range of allowed number of rules. scikit-learn's DT requires
    # `max_leaf_nodes` to be at least 2.
    K_min = 2
    # Earlier, I had this comment and used K_max=128: DTs are typically grown
    # and then pruned, thus give a little bit more leeway wrt to rule count.
    #
    # However, I know that some of the learning tasks have many unique matching
    # patterns (~500) and thus I push this further up. I also increase the upper
    # bound on ccp_alpha to allow for more aggressive pruning.
    #
    # Note that the scikit-learn docs say “the tree construction algorithm
    # attempts to generate balanced trees, they will not always be balanced.”
    K_max = min(N, 1024)

    return (;
        # Additional stuff that may be helpful to keep track of but isn't
        # directly a model hyperparameter at the Julia level.
        info=(; K_min, K_max),
        # The actual hyperparameters.
        hps_vary=(;
            # min_samples_leaf::Int = 1::(_ ≥ 0)
            min_samples_leaf=Int ∘ round ∘ mkscale_log(1.0, min(0.05N, 50)),
            # Note that the value of `min_samples_split` is post-hoc fixed to be
            # at least `2 * min_samples_leaf` but this wastes samples. Ergo I
            # wrote an extension.
            # min_samples_split::Int = 2::(_ ≥ 0)
            # min_samples_split=Int ∘ round ∘
            #                   mkscale_log(2, min(round(Int, 0.05 * N), 50)),
            ext_min_samples_split_above_minimum=mkscale_mix([
                0.25 => mkscale_const(0),
                0.75 => Int ∘ round ∘ mkscale_log(1.0, min(0.1N, 100)),
            ]),
            # Grow a tree with max_leaf_nodes in best-first fashion. Best nodes
            # are defined as relative reduction in impurity. If None then
            # unlimited number of leaf nodes.
            max_leaf_nodes=Int ∘ round ∘
                           mkscale_log(float(K_min), float(K_max)),
            # Pruning parameter on a sane scale: Some configs should not be
            # post-hoc pruned and others should not pruned too agreessively.
            #
            # This is a rate of `α_max`. Why not 1.0 as an upper bound? Because
            # `α_max` is computed on a very non-restrictive reference tree and
            # most other trees (different `min_samples_*` etc.) are in a very
            # different (lower `ccp_alpha`) regime apparently (higher
            # `ext_rate_ccp_alpha` would mean pruning to a stump too often (and
            # I don't have configs to waste). `0.5·α_max` can be seen as a
            # conservative buffer from pruning too much.
            ext_rate_ccp_alpha=mkscale_mix([
                0.25 => mkscale_const(0.0),
                0.75 => mkscale_log(1e-10, 0.5),
            ]),
            # Minimum impurity decrease–based regularization on a sane scale. In
            # 50% of cases, do not regularize like this at all (it can really
            # restrict growth). The other 50% of the time, regularize but
            # heavily bias this towards 0.
            ext_logq_min_impurity_decrease=mkscale_mix([
                0.5 => mkscale_const(-1.0),
                0.5 => mkscale_minmax(0.0, 1.0),
            ]),
        ),
    )
end
