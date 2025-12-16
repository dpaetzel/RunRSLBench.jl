using Arrow
using ReverseDiff: ReverseDiff
using Turing

using RunRSLBench.Experiments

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

function _sample_mae(seedtrain, nsample, nchains)
    df = loadfinals()

    @rsubset! df string($"params.run.seedtrain") == seedtrain

    metric = "metrics.test.abserr.y_pred_dgp.mean.mean"

    # Check whether the Gamma was parametrized correctly.
    @assert mean(Gamma(2.0, 3.0 / 2.0)) == 3.0

    n_algvars = length(unique(df.var"params.idx_algvar"))
    n_dgps = length(unique(df.var"params.idx_dgp"))

    # Look at the prior.
    prior = mae_model(
        missing,
        df.var"params.idx_algvar",
        df.var"params.idx_dgp",
        df.var"params.dgp.DX_std",
        df.var"params.dgp.K_std",
        df.var"params.dgp.rcm_std",
        n_algvars,
        n_dgps;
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

    # The conditioned model.
    model = mae_model(
        df[:, metric],
        df.var"params.idx_algvar",
        df.var"params.idx_dgp",
        df.var"params.dgp.DX_std",
        df.var"params.dgp.K_std",
        df.var"params.dgp.rcm_std",
        n_algvars,
        n_dgps,
    )

    # “Pre-recorded tapes should only be used if you are absolutely certain that
    # the sequence of operations performed in your code does not change between
    # different executions of your model.” I AM absolutely certain, look at my
    # model.
    chain = sample(
        model,
        NUTS(; adtype=AutoReverseDiff(true)),
        MCMCThreads(),
        nsample,
        nchains,
    )

    fname = savename("chain_mae", (;), "arrow")
    dpath = datadir("20-algorithms", "sample_finals")
    mkpath(dpath)
    fpath = dpath * "/" * fname
    Arrow.write(fpath, chain)
    @info "Wrote chains to $fpath."

    return nothing
end
