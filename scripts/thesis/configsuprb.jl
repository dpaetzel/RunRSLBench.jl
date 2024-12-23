using RunRSLBench.SupRB: SupRBRegressor, SupRBResult
SupRB = SupRBRegressor

hpsfixed(::Type{SupRB}, N; testonly=false) = (;
    n_iter=testonly ? 2 : 32,
    n_initial_rules=0,
    n_rules=4,
    verbose=0,
    # Disable early stopping.
    early_stopping_patience=-1,
    # early_stopping_delta=todo,
    # Maybe tune this as well but as long as it's high enough we're probably
    # fine, see https://github.com/heidmic/suprb/issues/167 .
    rule_generation__delay=146,
)

function hpsvary(::Type{SupRB}, hps_fixed, N)
    return (;
        # Additional stuff that may be helpful to keep track of but isn't
        # directly a model hyperparameter at the Julia level.
        info=(;),
        # The actual hyperparameters.
        #
        # See https://github.com/heidmic/suprb/issues/167 .
        hps_vary=(;
            rule_generation__mutation__sigma_factor=mkscale_minmax(
                # TODO Does 0.0 really make sense for this?
                0.0f0,
                1.0f0,
            ),
            rule_generation__init__fitness__alpha=mkscale_minmax(
                0.01f0,
                0.2f0,
            ),
            solution_composition__crossover=mkscale_discrete([
                :NPoint,
                :Uniform,
            ]),
            solution_composition__crossover__crossover_rate=mkscale_minmax(
                0.7f0,
                1.0f0,
            ),
            solution_composition__crossover__n=mkscale_discrete(1:10),
            solution_composition__init__p=mkscale_minmax(0.3f0, 0.8f0),
        ),
    )
end

"""
The rate of overall fitness progress that has been made during the last
`rate_iters * n_iter` iterations.

# Arguments

- `rate_iters::Real=0.1`: Rate in [0, 1] of total iterations to consider
  (rounded up and at least 1). `0.1` means that we consider the 10% last
  iterations.
"""
function convergencescore(::SupRB, model::SupRBResult; rate_iters::Real=0.1)
    iterfitness = model.pymodel.logger_.metrics_["elitist_fitness"]

    # The Dict uses Python indexing which starts at 0. Transform to a vector
    # sorted by keys.
    iterfitness = get.(Ref(iterfitness), 0:(length(iterfitness) - 1), missing)

    n_iter = length(iterfitness)

    # TODO Reduce duplication with SupRB

    # How many iterations to consider, at least 1.
    niter = max(ceil(Int, rate_iters * n_iter), 1)

    return (iterfitness[end] - iterfitness[end - niter]) /
           # (maximum(iterfitness) - minimum(iterfitness) + nextfloat(0.0f0))
           # Since SupRB is monotonous, we can spare a few cycles.
           (iterfitness[end] - iterfitness[begin] + nextfloat(0.0f0))
end

function getmetrics(::SupRB, model::SupRBResult)
    metrics = model.pymodel.logger_.metrics_

    # Initialize an empty DataFrame
    df = DataFrame(; iter=Int[])

    # Merge all metrics by iter keys
    for (metric, itervals) in metrics
        # Create a temporary DataFrame for the current metric
        df_ = DataFrame(;
            iter=collect(keys(itervals)),
            value=collect(values(itervals)),
        )

        # Rename value column to the metric name
        rename!(df_, :value => metric)

        # Perform outer join with the result DataFrame
        if isempty(df)
            df = df_
        else
            df = outerjoin(df, df_; on=:iter)
        end
    end

    return df
end

function plotconvergence(::SupRB, model::SupRBResult)
    fig = Figure()
    ax = Axis(fig[1, 1])
    for metric in [
        "elitist_fitness",
        "population_fitness_median",
        "population_fitness_percentile90",
    ]
        local fitnesses = sort(model.pymodel.logger_.metrics_[metric])
        scatter!(
            ax,
            collect(keys(fitnesses)),
            collect(values(fitnesses));
            label=metric,
        )
        lines!(ax, collect(keys(fitnesses)), collect(values(fitnesses)))
    end
    axislegend(ax; position=(0.1, 1))
    display(fig)
    println()
    @warn "Not yet storing SupRB convergence plots"
    return nothing
end

"""
Plot the DGP against each model in the population.
"""
function plotpop(::SupRB, dgp, model::SupRBResult)
    if dimensions(dgp) == 2
        for sol in model.pymodel.solution_composition_.population_
            fig = Figure(;
                size=(600, 300),
                palette=(; linestyle=[:solid, :dash, :dot, :dashdot],),
            )
            ax = Axis(fig[1, 1])
            for cond in dgp.conditions
                poly!(ax, cond; args_poly_condset...)
            end
            ax = Axis(fig[1, 2])

            for cond in rules(type_model, model).intervals
                poly!(ax, cond; args_poly_condset...)
            end
            display(current_figure())
            println()
        end
    end
end
