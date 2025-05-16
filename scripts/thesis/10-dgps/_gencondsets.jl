# This file is sent to all workers by gencondsets.jl (which is itself a
# Comonicon CLI app and cannot itself be sent to all workers straightforwardly).
using DataFramesMeta
using Distributions
using Random

using RSLModels.Intervals
using RSLModels.Utils

function mysample1(
    rng,
    DX,
    rate_coverage_min;
    usemmap=false,
    n_intervals_max=100,
    fixed_alpha_beta_smin=false,
    mean_beta_min=0.01f0,
    mean_beta_max=0.99f0,
    rate_var_beta_min=0.0f0,
    rate_var_beta_max=1.0f0,
)
    if fixed_alpha_beta_smin
        spread_min = 0.0f0
        dist = Beta(1.0f0, 1.0f0)
    else
        mean_beta = Float32(rand(rng, Uniform(mean_beta_min, mean_beta_max)))
        rate_var_beta = Float32(rand(rng, Uniform(rate_var_beta_min, rate_var_beta_max)))
        spread_min = 0.0f0

        vardist = varfromrate(mean_beta, rate_var_beta)
        dist = fit_moments(Beta, mean_beta, vardist)
    end

    intervals, rate_coverage, M = draw_intervals(
        rng,
        DX;
        rate_coverage_min=rate_coverage_min,
        params_spread=(; a=dist.α, b=dist.β),
        spread_min=spread_min,
        usemmap=usemmap,
        n_intervals_max=n_intervals_max,
        # verbose=10,
    )

    K = length(intervals)
    volumes = Intervals.volume.(intervals)
    rate_overlap = overlap_rate(intervals)

    # Prefer Tuple over Dict because this keeps the order.
    return (;
        DX=DX,
        rate_coverage_min=rate_coverage_min,
        rate_coverage=rate_coverage,
        K=K,
        volume_mean=mean(volumes),
        volume_var=var(volumes),
        rate_overlap=rate_overlap,
        mean_beta=mean(dist),
        rate_var_beta=fixed_alpha_beta_smin ? NaN : rate_var_beta,
        spread_min=spread_min,
        a=dist.α,
        b=dist.β,
        intervals=intervals,
    )
end

function mysample1(DX, rate_coverage_min; kwargs...)
    return mysample1(rand(1:typemax(Int)), DX, rate_coverage_min; kwargs...)
end
