module SupRB

using MLJModelInterface: MLJModelInterface
const MMI = MLJModelInterface
using PyCall
using Random
using RSLModels.Models
using Tables

export SupRBRegressor, SupRBResult, suprbfitness

const PYSupRB = PyNULL()
const PYES1xLambda = PyNULL()
const PYGeneticAlgorithm = PyNULL()
const PYHalfNormIncrease = PyNULL()
const PYMeanInit = PyNULL()
const PYVolumeWu = PyNULL()
const PYBitFlips = PyNULL()
const PYNPoint = PyNULL()
const PYUniform = PyNULL()
const PYRandomInit = PyNULL()
const PYDummyRegressor = PyNULL()
const PYDefaultLogger = PyNULL()

# See also https://github.com/heidmic/suprb/issues/167 .

function __init__()
    # TODO Consider to use SupRBWrapper so I don't have to do all this?
    copy!(PYSupRB, pyimport("suprb")["SupRB"])
    copy!(PYES1xLambda, pyimport("suprb.optimizer.rule.es")["ES1xLambda"])
    copy!(
        PYGeneticAlgorithm,
        pyimport("suprb.optimizer.solution.ga")["GeneticAlgorithm"],
    )
    copy!(
        PYHalfNormIncrease,
        pyimport("suprb.optimizer.rule.mutation")["HalfnormIncrease"],
    )
    copy!(PYMeanInit, pyimport("suprb.rule.initialization")["MeanInit"])
    copy!(PYVolumeWu, pyimport("suprb.rule.fitness")["VolumeWu"])
    copy!(
        PYBitFlips,
        pyimport("suprb.optimizer.solution.ga.mutation")["BitFlips"],
    )
    copy!(
        PYNPoint,
        pyimport("suprb.optimizer.solution.ga.crossover")["NPoint"],
    )
    copy!(
        PYUniform,
        pyimport("suprb.optimizer.solution.ga.crossover")["Uniform"],
    )
    copy!(
        PYRandomInit,
        pyimport("suprb.solution.initialization")["RandomInit"],
    )
    copy!(PYDummyRegressor, pyimport("sklearn.dummy")["DummyRegressor"])
    copy!(PYDefaultLogger, pyimport("suprb.logging.default")["DefaultLogger"])
    return nothing
end

struct SupRBResult
    pymodel
end

# Defines the SupRB struct, a clean! method and a keyword constructor.
MMI.@mlj_model mutable struct SupRBRegressor <: MMI.Deterministic
    n_iter::Int = 32::(_ >= 1)
    n_initial_rules::Int = 0::(_ >= 0)
    n_rules::Int = 4::(_ >= 1)
    # matching_type: MatchingFunction = None,
    # matching_type = matching_type
    rng::Union{AbstractRNG,Integer} = Random.GLOBAL_RNG
    verbose::Int = 1::(_ >= 0)
    # logger: BaseLogger = None,
    # logger = logger
    # TODO Get a reasonable range for this
    early_stopping_patience::Int = -1
    early_stopping_delta::Float64 = 0.0::(_ >= 0.0)

    # Rule generation/ES parameters. See also
    # https://github.com/heidmic/suprb/issues/167 .
    rule_generation__mutation__sigma_factor::Float64 = 0.5::(0.0 <= _ <= 1.0)
    rule_generation__init__fitness__alpha::Float64 = 0.1::(0.0 <= _)
    rule_generation__delay::Int = 146::(0 <= _)

    # Solution composition/GA parameters. See also
    # https://github.com/heidmic/suprb/issues/167 .
    #
    # Probability of ones in solution composition (i.e. probability of rule
    # activation). Michael says: “ist der default nicht so geil, aber ginge
    # schon”
    solution_composition__init__p::Float64 = 0.5::(0.0 <= _ <= 1.0)
    solution_composition__crossover::Symbol =
        :NPoint::(_ ∈ [:NPoint, :Uniform])
    solution_composition__crossover__crossover_rate::Float64 =
        0.8::(0.0 <= _ <= 1.0)
    # Only relevant if `solution_composition__crossover == :NPoint`.
    solution_composition__crossover__n::Int = 3::(_ >= 1)
end

# https://github.com/JuliaAI/DecisionTree.jl/blob/8d565b562887f081c5076496b610dbea4c56dca9/src/DecisionTree.jl#L158
mkrng(rng::Random.AbstractRNG) = rng
mkrng(seed::T) where {T<:Integer} = Random.Xoshiro(seed)

function MMI.fit(model::SupRBRegressor, verbosity, X, y)
    Xmat = Tables.matrix(X)
    N, DX = size(Xmat)
    pymodel = PYSupRB(;
        # We parallelize at another level.
        n_jobs=1,
        # Since I'm not sure right now how RNGs interact from Julia to Python/C,
        # we'll simply use a seed here. This is the range of allowed NumPy
        # legacy RNG seeds.
        n_iter=model.n_iter,
        n_initial_rules=model.n_initial_rules,
        n_rules=model.n_rules,
        # matching_type=model.matching_type,
        # rule_generation=model.rule_generation,
        # solution_composition=model.solution_composition,
        random_state=rand(mkrng(model.rng), 0:(2^32 - 1)),
        verbose=model.verbose,
        # logger=model.logger,
        early_stopping_patience=model.early_stopping_patience,
        early_stopping_delta=model.early_stopping_delta,
        logger=PYDefaultLogger(),

        # Parameters from heider2022e/heider2023c. See also
        # https://github.com/heidmic/suprb/issues/167 .
        #
        # Defaults for other parameters of `PYES1xLambda` are:
        # - n_iter: int = 10_000,
        # - lmbda: int = 20,
        # - operator: str = '&',
        # - delay: int = 146,
        # - origin_generation: RuleOriginGeneration = Matching(),
        # - init: RuleInit = MeanInit(),
        # - mutation: RuleMutation = HalfnormIncrease(sigma=1.22),
        # - selection: RuleSelection = Fittest(),
        # - acceptance: RuleAcceptance = Variance(),
        # - constraint: RuleConstraint = CombinedConstraint(MinRange(), Clip()),
        # - random_state: int = None,
        # - n_jobs: int = 1,
        rule_generation=PYES1xLambda(;
            delay=model.rule_generation__delay,
            # Defaults for other parameters of `PYHalfNormIncrease` are:
            # - matching_type: MatchingFunction = None,
            mutation=PYHalfNormIncrease(;
                # SupRB HPO Python code multiplies this by `sqrt(DX)` as well.
                # https://github.com/heidmic/suprb-experimentation/blob/main/runs/comparisons/suprb_tuning.py#L86
                sigma=model.rule_generation__mutation__sigma_factor * sqrt(DX),
            ),
            # Defaults for other parameters of `PYMeanInit` are:
            # - model=Ridge(alpha=0.01)
            # - matching_type: MatchingFunction =None
            init=PYMeanInit(;
                # Since MAE is the predictive performance objective, use median.
                model=PYDummyRegressor(; strategy="median"),
                fitness=PYVolumeWu(;
                    alpha=model.rule_generation__init__fitness__alpha,
                ),
            ),
        ),
        # Defaults for other parameters of `PYGeneticAlgorithm` are:
        # - elitist_ratio: float = 0.17,
        # - mutation: SolutionMutation = BitFlips(mutation_rate=0.001),
        # - selection: SolutionSelection = Tournament(),
        # - archive: SolutionArchive = Elitist(),
        # - warm_start: bool = True,
        solution_composition=PYGeneticAlgorithm(;
            n_iter=32,
            population_size=32,
            crossover=if model.solution_composition__crossover == :NPoint
                PYNPoint(;
                    crossover_rate=model.solution_composition__crossover__crossover_rate,
                    n=model.solution_composition__crossover__n,
                )
            else
                PYUniform(;
                    crossover_rate=model.solution_composition__crossover__crossover_rate,
                )
            end,
            # Defaults for other parameters of PYRandomInit for are:
            # - mixing: MixingModel = ErrorExperienceHeuristic()
            # - fitness: SolutionFitness = ComplexityWu()
            init=PYRandomInit(; p=model.solution_composition__init__p),
        ),
    )
    pymodel.fit(Xmat, y)

    fitresult = SupRBResult(pymodel)
    cache = nothing
    report = (;)

    return fitresult, cache, report
end

function MMI.predict(model::SupRBRegressor, fitresult, Xnew)
    Xnewmat = Tables.matrix(Xnew)
    yhat = fitresult.pymodel.predict(Xnewmat)
    return vec(yhat)
end

MMI.input_scitype(::Type{<:SupRBRegressor}) = MMI.Table(MMI.Continuous)
MMI.target_scitype(::Type{<:SupRBRegressor}) = AbstractVector{MMI.Continuous}

MMI.fitted_params(model::SupRBRegressor, fitresult) = fitresult

# TODO If fully package, fill out remaining fields
# MMI.load_path(::Type{<:SupRBRegressor}) = ""
# MMI.package_name(::Type{<:SupRBRegressor}) = "Unknown"
# MMI.package_uuid(::Type{<:SupRBRegressor}) = "Unknown"
# MMI.package_url(::Type{<:SupRBRegressor}) = "unknown"
# MMI.is_pure_julia(::Type{<:SupRBRegressor}) = false
# MMI.package_license(::Type{<:SupRBRegressor}) = "unknown"

# TODO Maybe return user-friendly form of fitted parameters

# Optional, to avoid redundant calculations when re-fitting machines associated with a model:
# MMI.update(model::SupRBRegressor, verbosity, old_fitresult, old_cache, X, y) =
#     MMI.fit(model, verbosity, X, y)

# Optional, to specify default hyperparameter ranges (for use in tuning).
# MMI.hyperparameter_ranges(SupRBRegressor) = (max_trials = (1, typemax(Int)))

# Optionally, to customized support for serialization of machines (see
# Serialization).
# MMI.save(filename, model::SomeModel, fitresult; kwargs...) = fitresult
# MMI.restore(filename, model::SomeModel, serializable_fitresult) -> serializable_fitresult

"""
SupRB's default fitness function.

Note that SupRB computes `max_genome_length` statically from hyperparameters as
`n_rules * n_iter .+ n_initial_rules`.
"""
function suprbfitness(mse, nrules_ndef, max_genome_length; alpha=0.3)
    cnorm = 1 - nrules_ndef / max_genome_length
    beta = 2
    pacc = exp(-beta * mse)
    return ((1 + alpha^2) * pacc * cnorm) / (alpha^2 * pacc + cnorm) * 100
end

function suprbfitness(dgp, X, y, max_genome_length; alpha=0.3)
    mse = sum((output_mean(dgp, X) .- y) .^ 2) / length(y)
    nrules_ndef = count([!cond.isdefault for cond in dgp.conditions])
    return suprbfitness(mse, nrules_ndef, max_genome_length; alpha=alpha)
end

end
