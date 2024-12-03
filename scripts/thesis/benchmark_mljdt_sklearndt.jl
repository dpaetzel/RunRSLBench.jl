using BenchmarkTools
using MLJ
using RunRSLBench.SklearnDT

DT = @load DecisionTreeRegressor pkg = DecisionTree verbosity = 0

N = 300
X, y = MLJ.table(rand(300, 2)), randn(300)

function mlj(N, X, y)
    model = DT(;
        max_depth=-1,
        min_samples_leaf=5,
        min_samples_split=2,
        min_purity_increase=0.0,
        n_subfeatures=0,
        post_prune=false,
        merge_purity_threshold=1.0,
        feature_importance=:impurity,
    )
    mach = machine(model, X, y)
    fit!(mach; verbosity=0)
    return mach
end

function sklearn(N, X, y)
    model = DTRegressor(;
        criterion="squared_error",
        splitter="best",
        max_depth=nothing,
        min_samples_leaf=5,
        min_samples_split=2,
        min_weight_fraction_leaf=0.0,
        max_features=nothing,
        max_leaf_nodes=nothing,
        min_impurity_decrease=0.0,
        ccp_alpha=0.0,
    )
    mach = machine(model, X, y)
    fit!(mach; verbosity=0)
    return mach
end

@benchmark mlj(N, X, y)
@benchmark sklearn(N, X, y)
