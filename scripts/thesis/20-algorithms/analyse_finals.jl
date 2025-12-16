using Dates
using Distributions
using LinearAlgebra
using ReverseDiff: ReverseDiff
using Turing

using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings
using PlotUtils

using RunRSLBench.Experiments

groupby_grid =
    ["params.dgp.DX", "params.dgp.K", "params.dgp.rate_coverage_min"]

groupby_dgp = [
    # Keep these.
    "params.dgp.DX",
    "params.dgp.K",
    "params.dgp.rate_coverage_min",
    "params.dgp.rate_coverage",
    "params.dgp.rate_overlap",
    # Group by these.
    "params.dgp.sha_condset",
    "params.dgp.seeddgp",
]

groupby_algvar = ["params.algorithm", "params.variant"]

groupby_run = [
    "params.run.idx_rep"
    "params.run.seedtrain"
]

@model function mae_model(
    y,
    idx_algvar,
    idx_dgp,
    DX_std,
    K_std,
    rcm_std,
    n_alg,
    n_dgp;
    prioronly=false,
)
    # Algorithm-specific parameters.
    #
    # See `overview(df, metric)` for why these are sensible and weakly
    # informative.
    #
    # Modelling α[i] ~ Normal(μ_family[i], σ_family[i]) was shortly
    # considered but dropped for simplicity.
    α ~ filldist(Normal(-1, 1.5), n_alg)
    β_DX ~ filldist(Normal(0, 1), n_alg)
    β_K ~ filldist(Normal(0, 1), n_alg)
    β_rcm ~ filldist(Normal(0, 1), n_alg)

    # DGP random effects.
    # “Mathematically identical but much more difficult for the sampler.”
    # σ_u ~ Exponential(1)
    # u ~ filldist(Normal(0, σ_u), n_dgp)
    σ_u ~ Exponential(1)
    u_raw ~ filldist(Normal(0, 1), n_dgp)
    u = σ_u .* u_raw

    # Vectorized likelihood.
    log_μ =
        α[idx_algvar] .+ β_DX[idx_algvar] .* DX_std[idx_dgp] .+
        β_K[idx_algvar] .* K_std[idx_dgp] .+
        β_rcm[idx_algvar] .* rcm_std[idx_dgp] .+ u[idx_dgp]
    μ = exp.(log_μ)
    μ_safe = max.(μ, 1e-10)

    # Algorithm-specific shape.
    ν ~ filldist(LogNormal(4, 1), n_alg)
    # ν_safe = max.(ν[idx_algvar], 1e-10)

    # Need to deactivate the y-Gamma-line if I don't want to pass y.
    if !prioronly
        # Julia's Gamma is in shape+scale form: mean = shape × scale.
        y .~ Gamma.(ν[idx_algvar], μ_safe ./ ν[idx_algvar])
        # Check whether ν is the reason for slow sampling.
        # y .~ Gamma.(50.0, μ_safe ./ 50.0)
        # Approximation for faster sampling.
        # TODO If using this, note that check with Gamma for future work
        # σ_obs ~ filldist(Exponential(1), n_alg)
        # y .~ LogNormal.(μ_safe, σ_obs[idx_algvar])
    end

    return (; μ, ν, α, u)
end

# check how fast one call is (if fast, then gradient is the problem)

function analyse()
    df = loadfinals()

    # Display total runtime.
    display(
        @chain df begin
            @rsubset string($"params.run.seedtrain") == "100"
            @rtransform $"d" = Dates.value($"duration")
            @combine $"Σ_seedtrain=100 duration" =
                Dates.canonicalize(Millisecond(div(sum($"d"), 45)))
        end
    )

    # Join MAEs of the (three) test sets. Since they have the same size, the
    # results equals a test set of 3× the size.
    @rtransform! df $"metrics.test.abserr.y.mean.mean" =
        mean(values(AsTable(Cols(r"^metrics\.test\.abserr\.y\.mean\..*$"))))

    @rtransform! df $"metrics.test.abserr.y_pred_dgp.mean.mean" = mean(
        values(
            AsTable(Cols(r"^metrics\.test\.abserr\.y_pred_dgp\.mean\..*$")),
        ),
    )

    # Only keep the small dataset variants for now.
    @rsubset! df string($"params.run.seedtrain") == "100"

    # Quick first viz.
    mapKDX = AOG.mapping(;
        row="params.dgp.K" => AOG.nonnumeric,
        col="params.dgp.DX" => AOG.nonnumeric,
    )
    layers =
        AOG.data(@rsubset df $"params.dgp.rate_coverage_min" == 0.8) *
        mapKDX *
        AOG.mapping(
            "params.variant",
            # "metrics.test.abserr.y.mean.mean",
            "metrics.test.abserr.y_pred_dgp.mean.mean",
        ) *
        AOG.visual(Scatter)
    fig = AOG.draw(layers)
    display(fig)
    println()

    # Get DGPs in the canonical order and add those indices to the data.
    dfdgps, _ = hpo_dgps()
    @chain dfdgps begin
        @transform! $"params.idx_dgp" = 1:(nrow(dfdgps))
        @select! Cols(:sha, :seeddgp, "params.idx_dgp")
    end
    # Add index column by joining.
    df = innerjoin(
        df,
        dfdgps;
        on=[
            "params.dgp.sha_condset" => "sha",
            "params.dgp.seeddgp" => "seeddgp",
        ],
    )

    # Define a canonical algvar order.
    @rtransform! df $"params.algvar" =
        $"params.algorithm" * " " * string($"params.variant")
    algvars = @chain df begin
        getproperty("params.algvar")
        unique
        sort
    end
    algvars_inv = Dict(algvars .=> 1:length(algvars))
    @rtransform! df $"params.idx_algvar" = algvars_inv[$"params.algvar"]

    # Select relevant data, scale & center, transform to matrix.
    metric = "metrics.test.abserr.y_pred_dgp.mean.mean"
    dfdata = @chain df begin
        @select Cols(
            "params.idx_dgp",
            "params.dgp.DX",
            "params.dgp.K",
            "params.dgp.rate_coverage_min",
            "params.idx_algvar",
            "params.run.idx_rep",
            metric,
        )
        @transform $"params.dgp.DX_std" =
            ($"params.dgp.DX" .- mean($"params.dgp.DX")) ./
            std($"params.dgp.DX")
        @transform $"params.dgp.K_std" =
            ($"params.dgp.K" .- mean($"params.dgp.K")) ./ std($"params.dgp.K")
        # Not quite std but nevermind.
        @transform $"params.dgp.rcm_std" =
            $"params.dgp.rate_coverage_min" .-
            mean($"params.dgp.rate_coverage_min")
    end

    # Show an overview for rough prior range calibration.
    overview(df, metric)

    # Check whether the Gamma was parametrized correctly.
    @assert mean(Gamma(2.0, 3.0 / 2.0)) == 3.0

    # Look at the prior.
    prior = mae_model(
        missing,
        dfdata.var"params.idx_algvar",
        dfdata.var"params.idx_dgp",
        dfdata.var"params.dgp.DX_std",
        dfdata.var"params.dgp.K_std",
        dfdata.var"params.dgp.rcm_std",
        length(algvars),
        nrow(dfdgps);
        prioronly=true,
    )
    # One draw from the joint prior.
    # prior()
    # Many draws from the prior.
    chains_prior = sample(prior, Prior(), 1000)
    # μ is only in the gq.
    gq = generated_quantities(prior, chains_prior)
    println("Prior predictive check:")
    display(summarystats([μ for q in gq for μ in q.μ]))

    # Sample the model.
    model = mae_model(
        dfdata[:, metric],
        dfdata.var"params.idx_algvar",
        dfdata.var"params.idx_dgp",
        dfdata.var"params.dgp.DX_std",
        dfdata.var"params.dgp.K_std",
        dfdata.var"params.dgp.rcm_std",
        length(algvars),
        nrow(dfdgps),
    )

    # “Pre-recorded tapes should only be used if you are absolutely certain that
    # the sequence of operations performed in your code does not change between
    # different executions of your model.” I AM absolutely certain, look at my
    # model.
    chain = sample(
        model,
        NUTS(; adtype=AutoReverseDiff(true)),
        MCMCThreads(),
        1000,
        4,
    )

    Main.@infiltrate
    error("Infiltrated")

    return nothing
end

function overview(df, metric)
    println("Pooled statistics of $metric:")
    display(summarystats(df[:, metric]))
    println()

    display(@by df ["params.idx_algvar"] :metric_mean = mean($metric))
    println()

    println(
        "Mean SD per grid cell: ",
        mean(
            (@by df groupby_grid $"std_per_grid_cell" =
                std($metric)).std_per_grid_cell,
        ),
    )
    println()

    let incellcv =
            (@by df Cols(groupby_algvar, groupby_dgp) $"out" =
                std($metric) / mean($metric)).out
        println("Summary stats of CV of all DGP×Algvar combos")
        display(summarystats(incellcv))
    end

    return nothing
end
