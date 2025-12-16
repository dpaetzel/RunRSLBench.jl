using Arrow
using JLD2
using Random
using ReverseDiff: ReverseDiff
using Turing

using RunRSLBench.Experiments
using RunRSLBench.Utils

function DrWatson._wsave(filename, ch::Chains, args...; kwargs...)
    return save_object(filename, ch)
end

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
    # μ = exp.(log_μ)
    # μ_safe = max.(μ, 1e-10)

    # Algorithm-specific shape.
    # ν ~ filldist(LogNormal(4, 1), n_alg)
    # ν_safe = max.(ν[idx_algvar], 1e-10)
    # In case I use LogNormal after all:
    σ_obs ~ filldist(Exponential(1), n_alg)

    # Need to deactivate the y-Gamma-line if I don't want to pass y.
    if !prioronly
        # Julia's Gamma is in shape+scale form: mean = shape × scale.
        # y .~ Gamma.(ν_safe[idx_algvar], μ_safe ./ ν_safe[idx_algvar])

        # Check whether ν is the reason for slow sampling.
        # y .~ Gamma.(50.0, μ_safe ./ 50.0)

        # Approximation for faster sampling:
        y .~ LogNormal.(log_μ, σ_obs[idx_algvar])
        # Equivalent to:
        # log_y = log.(y)
        # log_y .~ Normal.(log_μ, σ_obs[idx_algvar])
    end

    # return (; μ_safe, ν_safe, α, u)
    return (; log_μ, σ_obs, α, u)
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
    # display(summarystats([μ for q in gq for μ in q.μ_safe]))
    display(summarystats([exp(log_μ) for q in gq for log_μ in q.log_μ]))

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

    # Obtained by `rand(Int)` on 2025-12-16 16:24.
    seed = 4012497519168110872
    chain = sample(
        Random.Xoshiro(seed),
        model,
        # NUTS() means NUTS(-1, 0.65; kwargs...)
        #
        # NUTS default n_adapts (used when -1) (i.e. number of warmup samples)
        # is: min(1000, N ÷ 2). However, preliminary testing showed that I
        # should be fine with warmup as short as 250.
        #
        # NUTS default δ (i.e. target acceptance rate) is: 0.65.
        NUTS(
            min(300, nsample ÷ 2),
            0.65;
            # “Pre-recorded tapes should only be used if you are absolutely
            # certain that the sequence of operations performed in your code
            # does not change between different executions of your model.” I AM
            # absolutely certain, look at my model.
            adtype=AutoReverseDiff(true),
        ),
        MCMCThreads(),
        nsample,
        nchains,
    )

    config = tag!(Dict(pairs((; seed, nsample, nchains))))
    fpath = datadir(
        "20-algorithms",
        "sample_finals",
        savename("chains_mae", config, "jld2"),
    )
    safesave(fpath, chain)
    @info "Wrote chains to $fpath."

    @info "Performing MAP estimate …"
    map_est = maximum_a_posteriori(model)
    @info "Completed MAP estimate."

    fpath = datadir(
        "20-algorithms",
        "sample_finals",
        savename("map_mae", config, "jld2"),
    )
    safesave(fpath, map_est)
    @info "Wrote MAP estimate to $fpath."

    return nothing
end
