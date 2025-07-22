module XCSF

using JSON
using MLJModelInterface: MLJModelInterface
const MMI = MLJModelInterface
using PyCall
using Random
using StatsBase
using Tables

export XCSFRegressor, XCSFResult

const PYXCSF = PyNULL()
const PYEarlyStoppingCallback = PyNULL()
const PYSnapshotCallback = PyNULL()

function __init__()
    copy!(PYXCSF, pyimport("xcsf")."XCS")
    copy!(PYEarlyStoppingCallback, pyimport("xcsf")."EarlyStoppingCallback")
    copy!(PYSnapshotCallback, pyimport("xcsf")."SnapshotCallback")
    return nothing
end

struct XCSFResult
    pymodel_unpruned::PyObject
    pymodel_pruned::PyObject
end

# Defines the XCSF struct, a clean! method and a keyword constructor.
MMI.@mlj_model mutable struct XCSFRegressor <: MMI.Deterministic
    # Whether to seed the population with random rules.
    pop_init::Bool = true
    # Number of trials to execute for each xcs.fit().
    max_trials::Int32 = 1000::(_ > 0)
    # Maximum population size.
    pop_size::Int32 = 500::(_ > 0)
    # Whether to perform action set subsumption.
    set_subsumption::Bool = true
    # `theta_sub = factor_theta_sub / beta` is the minimum experience required
    # for a rule to be allowed to become a subsumer.
    factor_theta_sub::Float64 = 10.0::(_ >= 0)
    loss_func::String = "mae"::(_ ∈ ["mae", "mse", "rmse"])
    # Rule error below which accuracy is set to 1.
    e0::Float64 = 0.01::(_ >= 0)
    # Accuracy offset for rules with error above e0 (1=disabled).
    alpha::Float64 = 0.1::(1 >= _ >= 0)
    # Accuracy slope for rules with error above e0.
    nu::Float64 = 5.0::(_ > 0)
    # Learning rate for updating error, fitness, and set size.
    beta::Float64 = 0.1::(1 >= _ > 0)
    # Rate of fitness-worst rules with an increased deletion probability.
    delta::Float64 = 0.1::(1 >= _ >= 0)
    # Minimum experience before fitness used in probability of deletion.
    theta_del::Int32 = 20::(_ >= 0)
    # Initial rule fitness.
    init_fitness::Float64 = 0.01::(_ >= 0)
    # Initial rule error.
    init_error::Float64 = 0.0::(_ >= 0)
    # Parental selection.
    ea_select_type::String = "tournament"::(_ ∈ ["roulette", "tournament"])
    # Fraction of set size for tournament parental selection.
    ea_select_size::Float64 = 0.4::(_ > 0)
    # Average set time between EA invocations.
    ea_theta_ea::Int32 = 50::(_ > 0)
    # Number of offspring to create each EA invocation (use multiples of 2).
    ea_lambda::Int32 = 2::(_ > 0)
    # Probability of applying crossover.
    ea_p_crossover::Float64 = 0.8::(1 >= _ >= 0)
    # Rate to reduce offspring error by (1=disabled).
    ea_err_reduc::Float64 = 1.0::(1 >= _ >= 0)
    # Rate to reduce offspring fitness by (1=disabled).
    ea_fit_reduc::Float64 = 0.1::(1 >= _ >= 0)
    # Whether to try and subsume offspring rules.
    ea_subsumption::Bool = false
    # Whether to reset offspring predictions instead of copying.
    ea_pred_reset::Bool = false
    # Minimum spread of conditions randomly generated during population
    # initialization or covering.
    condition_spread_min::Float64 = 0.1::(_ >= 0)
    # Minimum value of each input space dimension (use min-max normalization!).
    x_min::Float64 = -0.1
    # Maximum value of each input space dimension (use min-max normalization!).
    # TODO Enforce x_max > x_min
    x_max::Float64 = 1.1
    # RNG.
    rng::Union{AbstractRNG,Integer} = Random.GLOBAL_RNG
    # Population file to seed the population with.
    population_file::Union{String,Nothing} = nothing
    # If population file is given, whether to fit on the given data after
    # copying the population from the file.
    forcefit::Bool = false
    # Number of snapshots to take of XCSF's population and return in the report.
    # Whenever a snapshot is taken, early stopping is considered as well.
    n_snapshots::Int = 100::(_ >= 0)
    # Parameters for the fast pruning filter.
    # Fast pruning threshold will be this times 1/beta.
    fastprune_threshold_factor::Float64 = 1.0::(_ >= 0)
    # Hardcoded for now to not overcomplicate HPO.
    # fastprune_field::String = "experience"
    # How many models to evaluate at the very most during fast pruning.
    fastprune_max_evals::Int = 4
end

# https://github.com/JuliaAI/DecisionTree.jl/blob/8d565b562887f081c5076496b610dbea4c56dca9/src/DecisionTree.jl#L158
mkrng(rng::Random.AbstractRNG) = rng
mkrng(seed::T) where {T<:Integer} = Random.Xoshiro(seed)

"""
`kwargs` can be used to overwrite parameters of `model`.
"""
function topymodel(config, DX; kwargs...)
    # We assess performance and take model snapshots `config.n_snapshots` times
    # during training (relevant for Early Stopping). If more assessments than
    # trials are requested, we simply make one assessment per trial.
    n_trials_per_epoch = Int(
        ceil(config.max_trials / min(config.n_snapshots, config.max_trials)),
    )

    kwargs = merge(
        (;
            x_dim=DX,
            y_dim=1,
            # 1 for supervised learning.
            n_actions=1,
            # We parallelize on another level.
            omp_num_threads=1,
            # Since I'm not sure right now how RNGs interact from Julia to Python/C,
            # we'll simply use a seed here. This is the range of allowed NumPy
            # legacy RNG seeds.
            random_state=rand(mkrng(config.rng), 0:(2^32 - 1)),
            pop_init=config.pop_init,
            # max_trials=config.max_trials,
            max_trials=100000,
            perf_trials=n_trials_per_epoch,
            pop_size=config.pop_size,
            set_subsumption=config.set_subsumption,
            theta_sub=ceil(Int, config.factor_theta_sub / config.beta),
            loss_func=config.loss_func,
            e0=config.e0,
            alpha=config.alpha,
            nu=config.nu,
            beta=config.beta,
            delta=config.delta,
            theta_del=config.theta_del,
            init_fitness=config.init_fitness,
            init_error=config.init_error,
            # Number of trials since its creation that a rule must match at least 1
            # input or be deleted. We disable this feature.
            m_probation=config.max_trials + 1000,
            # Rules should retain state across trials.
            stateful=true,
            # If enabled and overall system error is below e0, the largest of 2
            # roulette spins is deleted.
            compaction=false,
            ea=Dict(
                "select_type" => config.ea_select_type,
                "select_size" => config.ea_select_size,
                "theta_ea" => config.ea_theta_ea,
                "lambda" => config.ea_lambda,
                "p_crossover" => config.ea_p_crossover,
                "err_reduc" => config.ea_err_reduc,
                "fit_reduc" => config.ea_fit_reduc,
                "subsumption" => config.ea_subsumption,
                "pred_reset" => config.ea_pred_reset,
            ),
            # Supervised learning requires `"integer"` here.
            action=Dict("type" => "integer"),
            condition=Dict(
                "type" => "hyperrectangle_csr",
                "args" => Dict(
                    "eta" => 0.0,
                    "min" => config.x_min,
                    "max" => config.x_max,
                    "spread_min" => config.condition_spread_min,
                ),
            ),
            # TODO Support more than just constant models
            prediction=Dict("type" => "constant"),
            # `population_file=nothing` seems to throw an error so we rather just
            # not provide the param at all if it is `nothing`.
            (
                !isnothing(config.population_file) ?
                (; population_file=config.population_file) : (;)
            )...,
        ),
        # Make kwargs have precedence.
        NamedTuple(kwargs),
    )

    pymodel = PYXCSF(; kwargs...)

    return pymodel
end

function MMI.fit(config::XCSFRegressor, verbosity, X, y)
    X = Tables.matrix(X)
    N, DX = size(X)

    pymodel_unpruned = topymodel(config, DX)

    if !isnothing(config.population_file) && !config.forcefit
        @warn "population_file was supplied and forcefit==false, " *
              "skipping data processing and pruning"
        fitresult = XCSFResult(pymodel_unpruned, nothing)
        cache = nothing
        report = (;)
        return (; fitresult, cache, report)
    end

    # Note that we have to copy the data here once because the XCSF C library
    # requires arrays to be C contiguous but Julia provides Python with F
    # contiguous arrays (they are marked as such and NumPy alone would be fine
    # with it but not so the XCSF C library as of 2025-07-16, see
    # https://github.com/xcsf-dev/xcsf/issues/198).
    X = PyReverseDims(copy(X'))
    # Note that y does not have to transformed because we always assume it to be
    # a vector and not a matrix.

    n_trials_per_epoch = pymodel_unpruned.get_params()["perf_trials"]

    earlystoppingcallback = PYEarlyStoppingCallback(;
        # Which metric to monitor: {"train", "val"}. We simply monitor
        # train because we do not train-val split for now.
        monitor="train",
        # Trials with no improvement after which training will be stopped.
        # Note that early stopping is checked only after each epoch
        # anyways so we choose a number of epochs here.
        patience=5 * n_trials_per_epoch,
        # Whether to restore the best population after terminating. For
        # now I'll assume that compaction happens in the end and we
        # don't want do undo sensible stuff like that.
        # TODO Pretty sure that restore_best is broken (restores a very bad
        # population predicting 0 everywhere?!)
        # restore_best=true,
        # Minimum change to qualify as an improvement.
        min_delta=0,
        # Trials to wait before starting to monitor improvement.
        start_from=0,
        # Whether to display when an action is taken.
        verbose=verbosity >= 10,
    )

    (; fitresult, cache, report) =
        mktempdir(; prefix="xcsf_snapshots_") do path
            snapshotcallback = PYSnapshotCallback(;
                dirpath=path,
                save_freq=n_trials_per_epoch,
                verbose=false,
            )
            pymodel_unpruned.fit(
                X,
                y;
                verbose=true,
                # earlystoppingcallback,
                callbacks=[snapshotcallback],
            )

            snapshots = XCSFResult[]
            for fname in readdir(path)
                fpath = path * "/" * fname
                snapshot = PYXCSF()
                snapshot.load(fpath)
                push!(snapshots, XCSFResult(snapshot, nothing))
            end

            pymodel_pruned, rate_prune = binsearchprune(
                pymodel_unpruned,
                X,
                y;
                # Hardcoded for now to not overcomplicate HPO.
                field="experience",
                threshold=config.fastprune_threshold_factor * 1 / config.beta,
                max_evals=config.fastprune_max_evals,
            )
            verbosity >= 5 && @info "Fast pruning reduced model size from " *
                  "$length(parsepop(pymodel_unpruned)) to " *
                  "$length(parsepop(pymodel_pruned))"

            fitresult = XCSFResult(pymodel_unpruned, pymodel_pruned)
            cache = nothing
            report = NamedTuple([
                Symbol(k) => v for (k, v) in pymodel_unpruned.get_metrics()
            ])

            # Directory listing may not have the correct ordering, sort
            # snapshots in the same order as the other metrics.
            times = [s.pymodel_unpruned.time() for s in snapshots]
            perm = [findfirst(==(x), times) for x in report.trials]
            snapshots = snapshots[perm]
            @assert all(
                [s.pymodel_unpruned.time() for s in snapshots] .== report.trials,
            )

            report = merge(
                report,
                (;
                    n_iter=report.trials[end],
                    snapshots=Dict(
                        [s.pymodel_unpruned.time() for s in snapshots] .=> snapshots,
                    ),
                ),
            )
            return (; fitresult, cache, report)
        end

    return (; fitresult, cache, report)
end

function MMI.predict(config::XCSFRegressor, fitresult, Xnew; unpruned=false)
    Xnew = Tables.matrix(Xnew)
    # Note that we have to copy the data here once because the XCSF C library
    # requires arrays to be C contiguous but Julia provides Python with F
    # contiguous arrays (they are marked as such and NumPy alone would be fine
    # with it but not so the XCSF C library as of 2025-07-16, see
    # https://github.com/xcsf-dev/xcsf/issues/198).
    Xnew = PyReverseDims(copy(Xnew'))

    # Note further that similar to score(), if the match set is empty for a
    # given sample, the prediction will be set to zeros.
    yhat = if unpruned || isnothing(fitresult.pymodel_pruned)
        fitresult.pymodel_unpruned.predict((Xnew); cover=[0.0])
    else
        fitresult.pymodel_pruned.predict(Xnew)
    end
    @assert size(yhat, 2) == 1
    return vec(yhat)
end

MMI.input_scitype(::Type{<:XCSFRegressor}) = MMI.Table(MMI.Continuous)
MMI.target_scitype(::Type{<:XCSFRegressor}) = AbstractVector{MMI.Continuous}

MMI.fitted_params(config::XCSFRegressor, fitresult) = fitresult

# TODO If fully package, fill out remaining fields
# MMI.load_path(::Type{<:XCSFRegressor}) = ""
# MMI.package_name(::Type{<:XCSFRegressor}) = "Unknown"
# MMI.package_uuid(::Type{<:XCSFRegressor}) = "Unknown"
# MMI.package_url(::Type{<:XCSFRegressor}) = "unknown"
# MMI.is_pure_julia(::Type{<:XCSFRegressor}) = false
# MMI.package_license(::Type{<:XCSFRegressor}) = "unknown"

# TODO Maybe return user-friendly form of fitted parameters

# Optional, to avoid redundant calculations when re-fitting machines associated with a model:
# MMI.update(model::XCSFRegressor, verbosity, old_fitresult, old_cache, X, y) =
#     MMI.fit(model, verbosity, X, y)

# Optional, to specify default hyperparameter ranges (for use in tuning).
# MMI.hyperparameter_ranges(XCSFRegressor) = (max_trials = (1, typemax(Int)))

# Optionally, to customized support for serialization of machines (see
# Serialization).
# MMI.save(filename, model::SomeModel, fitresult; kwargs...) = fitresult
# MMI.restore(filename, model::SomeModel, serializable_fitresult) -> serializable_fitresult

function parsepop(pymodel)
    return_condition = true
    return_action = true
    return_prediction = true
    json_pop = pymodel.json(return_condition, return_action, return_prediction)
    return JSON.parse(json_pop)["classifiers"]
end

function _withpop_deprecated(config, jsonpop, DX)
    pymodel = mktemp() do fpath, io
        JSON.print(io, jsonpop)
        close(io)
        pymodel =
            topymodel(config, DX; pop_init=false, population_file=fpath)
        return pymodel
    end
    @assert parsepop(pymodel) == jsonpop["classifiers"]
    return pymodel
end

"""
Replace the population in the pymodel with the population given by `jsonpop`
(which must be in the XCSF JSON population format, see the XCSF wiki).
"""
function withpop!(pymodel::PyObject, jsonpop::Dict)
    pymodel = mktemp() do fpath, io
        JSON.print(io, jsonpop)
        close(io)
        # `clean=true` is required to fully remove the original population (e.g.
        # important if the new population is smaller than `pop_size` because
        # without `clean=true` a few rules from the old population are kept to
        # fill up the population).
        pymodel.json_read(fpath; clean=true)
        return pymodel
    end
    # This is tested in the pytests of the xcsf Python library. There is some
    # nuance (floating point accuracy stuff) to it so we don't make that check
    # here.
    # @assert parsepop(pymodel) == jsonpop["classifiers"]
    return pymodel
end

"""
Prune the given population by `factor`.

Look at each rule's `field`. If it is below `threshold`, consider it for
pruning. Of those candidates, remove the `factor` (a rate of candidates) ones
with the lowest values of `field`.
"""
function pruned(pop_orig, factor; threshold, field)
    # Sorting helps a lot here.
    sort!(pop_orig; by=r -> r[field])

    # Count rules with experience below threshold.
    idxok = findfirst(r -> r[field] >= threshold, pop_orig)
    # If there is no rule with a field value above the threshold, consider all
    # rules for pruning.
    nworse = if isnothing(idxok)
        @warn "No rule's $field is above the threshold of $threshold"
        length(pop_orig)
    else
        idxok - 1
    end

    # Compute how many to delete.
    ndel = floor(Int, factor * nworse)

    # Return worst case MAE if all rules would be deleted.
    if ndel == length(pop_orig)
        return Inf
    end

    # Delete the first (lowest experience) rules.
    pop = pop_orig[(ndel + 1):end]

    return pop
end

"""
Hypothetical MAE of the model resulting from `field` pruning the given
population with the given pruning `factor`.

Only rules with `field` below `threshold` will be considered for pruning (the
factor specifies the rate of such low-`field` rules that are pruned).
"""
function mae_pruned(
    pymodel::PyObject,
    X::PyObject,
    y,
    factor;
    threshold,
    field,
    pop_orig=parsepop(pymodel),
)
    N, DX = X.shape

    pop = pruned(pop_orig, factor; threshold, field)

    # Create a new pymodel that is an exact copy of the original one and then
    # load those rules as the new population.
    jsonpop = Dict("classifiers" => pop)
    pymodel_pruned = deepcopy(pymodel)
    withpop!(pymodel_pruned, jsonpop)

    ypred = pymodel.predict(X; cover=[0])
    # Reshape by explicit indexing to catch errors.
    @assert size(ypred, 2) == 1
    ypred = ypred[:, 1]
    return mean(abs.(y - ypred)), pymodel_pruned
end

function binsearchprune(pymodel, X::PyObject, y; threshold, max_evals, field)
    ypred = pymodel.predict(X; cover=[0])
    # Reshape by explicit indexing to catch errors.
    @assert size(ypred, 2) == 1
    ypred = ypred[:, 1]

    # Precompute this.
    pop_orig = parsepop(pymodel)

    mae_orig = mean(abs.(y - ypred))

    # Do binary search between these bounds.
    #
    # Initially set `hi` to 2.0 because we also want to consider the
    # case that all prunable rules are pruned and 2.0 results in
    # `mid=1.0`.
    pymodel_pruned, factor = let lo = 0.0, hi = 2.0, nevals = 0
        out = pymodel
        while nevals < max_evals
            mid = (lo + hi) / 2
            mae, pymodel_cand =
                mae_pruned(pymodel, X, y, mid; threshold, field, pop_orig)
            nevals += 1
            # If removing all the candidates is OK, abort the loop and
            # return 1.0 == 100%.
            if mid == 1.0 && mae <= mae_orig
                lo = 1.0
                out = pymodel_cand
                break
                # If pruning did not worsen MAE, try to prune more and store the
                # pruned model (because it's an OK result).
            elseif mae <= mae_orig
                lo = mid
                out = pymodel_cand
                # If pruning did worsen MAE, prune less (and do not store the
                # pruned model, because it's not an OK result).
            else
                hi = mid
            end
        end
        # `lo` is always a pruning factor that does not worsen MAE so we
        # return it (we want to be conservative here).
        out, lo
    end

    return pymodel_pruned, factor
end

end # module XCSF
