using Accessors
using MLFlowUtils
using MLJ
using Random
using LandscapeSimple

using RSLModels.Models
using RunRSLBench.Experiments

DT = @load DecisionTreeRegressor pkg = DecisionTree

function getdgps()
    # 642460 was run on 2024-11-13T17:19 and is the most recent gendgps.jl run
    # as of 2024-11-18.
    jobids = ["642460"]
    seedcs = 1
    seeddgp = 2
    # Load the most recent selection.
    git = nothing
    dgps, git_dgps =
        Experiments.dgps(jobids; seedcs=seedcs, seed=seeddgp, git=git)
    return (; dgps, git_dgps)
end

function doit(idx_dgp::Int=1; name_run::String="")
    # Range of allowed number of rules.
    K_min = 1
    K_max = 48
    max_depth_min = max(1, ceil(log2(K_min / 2)))
    max_depth_max = max(max_depth_min + 1, ceil(log2(K_max / 2)))

    hps_fixed = (;
        post_prune=true,
        # # Always consider all features.
        n_subfeatures=0,
    )

    hps_vary = (;
        # TODO Would love to do mkscale_minmax but then it uses Floats and
        # not Ints
        max_depth=mkscale_discrete(max_depth_min:max_depth_max),
        # TODO Choose sensible values for these
        # min_samples_leaf => 5,
        # min_samples_split=2,
        # min_purity_increase => 0.0,
        # # Always consider all features.
        # n_subfeatures => 0,
        # post_prune::Bool
        merge_purity_threshold=mkscale_minmax(0.0f0, 1.0f0),
        # feature_importance => :impurity,
    )

    # Generate `2^m` configurations deterministically.
    m = 4
    @warn "Still using m=4 when it should be m=7 in the end"
    seedconfigs = 31
    configs = configurations(Random.Xoshiro(seedconfigs), hps_vary; m=m)

    (; dgps, git_dgps) = getdgps()
    dgp = dgps.dgp[idx_dgp]
    sha_dgp = dgps.sha[idx_dgp]
    @info "Using DGPs from selection at Git commit $git_dgps."
    @info "DGP with index $idx_dgp corresponds to DGP with SHA $sha_dgp."

    # For each config, gen 3 training and 3 test sets (sizes N and 2N).
    seeddata = 3
    rngdata = Random.Xoshiro(seeddata)
    # Split RNG for test data.
    seeddata_test = rand(rngdata, 0:typemax(Int))
    rngdata_test = Random.Xoshiro(seeddata_test)
    N = 2^dimensions(dgp) * 100
    ntrain = 3
    ntest = 3
    nreps = 3
    @info "ntrain=$ntrain, $ntest=ntest, $nreps=nreps"
    datas = [draw_data(rngdata, dgp, N) for _ in 1:ntrain]
    datas_test = [draw_data(rngdata_test, dgp, 2 * N) for _ in 1:ntest]

    urlmlf = if gethostname == "anaxagoras"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)
    name_exp = "test_mljdt"
    @info "urlmlf=$urlmlf, name_exp=$name_exp"
    for config in configs
        runmlf(
            mlf,
            name_exp;
            check_gitdirty=false,
            rerun=true,
            (; sha_dgp, git_dgps)...,
            hps_fixed...,
            config...,
        ) do mlf, mlfrun, params_parent
            logparam(mlf, mlfrun, "name_run", name_run)
            # Fit `nreps` times on each training set.
            for (idx_train, (X, y, _)) in enumerate(datas)
                X = MLJ.table(X')
                for idx_rep in 1:nreps
                    runmlf(
                        mlf,
                        "test_mljdt";
                        # Note that we must not do `NamedTuple(params_parent)`
                        # before giving this to `runmlf(; params_parent=…)`
                        # because the the hashes do not match (`NamedTuple`
                        # hashes differ from `NTuple` hashes which is what
                        # `params_parent...` creates).
                        params_parent=params_parent,
                        check_gitdirty=false,
                        rerun=true,
                        idx_train=idx_train,
                        idx_rep=idx_rep,
                    ) do mlf, mlfrun, params
                        # Configure.
                        model =
                            DT(; rng=100 + idx_rep, hps_fixed..., config...)

                        # Fit.
                        mach = machine(
                            TransformedTargetModel(
                                model;
                                # Be careful here, probabilistic models are not
                                # supported (sample space transforms differ from
                                # deterministic transforms).
                                transformer=Standardizer(),
                            ),
                            X,
                            y,
                        )
                        fit!(mach; verbosity=0)

                        # Evaluate.
                        for (idx_test, (X_test, y_test, _)) in
                            enumerate(datas_test)
                            X_test = MLJ.table(X_test')
                            y_test_pred = predict(mach, X_test)
                            logmetric(
                                mlf,
                                mlfrun,
                                "mae",
                                mae(y_test_pred, y_test);
                                step=idx_test,
                            )
                            logmetric(
                                mlf,
                                mlfrun,
                                "rmse",
                                rmse(y_test_pred, y_test);
                                step=idx_test,
                            )
                        end
                    end
                end
            end

            return nothing
        end
    end

    return nothing

    # max_depth::Int                       = (-)(1)::(_ ≥ -1)
    # min_samples_leaf::Int                = 5::(_ ≥ 0)
    # min_samples_split::Int               = 2::(_ ≥ 2)
    # min_purity_increase::Float64         = 0.0::(_ ≥ 0)
    # n_subfeatures::Int                   = 0::(_ ≥ -1)
    # post_prune::Bool                     = false
    # merge_purity_threshold::Float64 = 1.0::(0 ≤ _ ≤ 1)
    # feature_importance::Symbol = :impurity::(_ ∈ (:impurity, :split))
    # rng::Union{AbstractRNG,Integer} = GLOBAL_RNG

end
