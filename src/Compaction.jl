module Compaction

using RSLModels.AbstractModels
using RSLModels.Intervals
using RSLModels.Models
using Random
using StatsBase

export compact, compact_ga

function _testdata(rng=Random.default_rng(), dim=3)
    N = 2^dim * 128
    X = rand(rng, dim, N)
    y = rand(rng, N)

    condset, _ = draw_intervals(dim)
    fixcondset!(condset, X)
    model, _ = Models.fitmodel(condset, X, y)

    return (model, X, y)
end

function compact_random(
    model,
    X,
    y;
    factor_max_mae_growth=1.01,
    transform=identity,
    verbosity=0,
)
    @warn "compact_random is suboptimal and needs to be wrapped in a " *
          "shuffle-and-restarts scheme to have any chance at finding " *
          "decent solutions"
    verbosity >= 10 &&
        @info "Model size before compaction: $(length(model.conditions))"

    N = length(y)
    M = Models.match(model, X)
    ypred = transform(output_mean(model, X; matching_matrix=M))
    ae = abs.(y .- ypred)

    mae_orig = mean(ae)
    mae_curr = mae_orig

    # k are rule indices.
    k = 1
    while k <= length(model.conditions)
        # The currently considered rule.
        cond = model.conditions[k]
        # Unused.
        # lomo = model.local_models[k]

        # Never prune default rules.
        if cond.isdefault
            k += 1
            continue
        end

        # Indices of data points matched by the currently considered rule.
        idx_match = M[:, k]
        # Data points matched by the currently considered rule.
        X_match = @view X[:, idx_match]
        y_match = @view y[idx_match]

        # Errors of the full model at the data points matched by the currently
        # considered rule.
        ae_match = @view ae[idx_match]

        # Rule set without the currently considered rule. Could pre-allocate but
        # due to changing model sizes yields overly complicated maintenance.
        # Allocation is probably not the bottleneck here.
        idx_notk = [1:(k - 1); (k + 1):length(model.conditions)]
        # TODO Could improve performance by only considering rules that match
        # at least one of `idx_match` (i.e. only rules overlapping with the
        # currently considered rule)
        conds_other = @view model.conditions[idx_notk]
        lomos_other = @view model.local_models[idx_notk]
        model_other = typeof(model)(
            conds_other,
            lomos_other;
            x_min=model.x_min,
            x_max=model.x_max,
        )

        # Matching matrix of the other rules but only at the data points matched
        # by the currently considered rule.
        M_match_other = @view M[idx_match, idx_notk]

        # Predictions of the other rules but only at the data points matched by
        # the currently considered rule.
        ypred_match_other = transform(
            output_mean(model_other, X_match; matching_matrix=M_match_other),
        )
        ae_match_other = abs.(y_match .- ypred_match_other)

        # Now, compute the hypothetical MAE based on the changed AE values.
        mae_hypothetical = mae_curr + sum(ae_match_other .- ae_match) / N

        # Note: Could probably also somehow look at a function of
        # `sum(ae_match_other .- ae_match) / N` directly that complicates code
        # unnecessarily.
        if mae_hypothetical ≤ factor_max_mae_growth * mae_orig
            # Remove the rule.
            model = model_other
            M = @view M[:, idx_notk]
            ypred[idx_match] = ypred_match_other
            ae[idx_match] = ae_match_other
            mae_curr = mae_hypothetical

            # Do not increase `k` since one rule was removed.
        else
            # Since no rule was removed, increase `k`.
            k += 1
        end
    end

    verbosity >= 10 &&
        @info "Model size after compaction: $(length(model.conditions))"

    return (; model, mae_orig, mae_new=mae_curr)
end

"""
    compact(model, X, y; transform = identity, factor_max_mae_growth = 1.01)

This is a greedy compaction algorithm. Greedy in the sense “hope to remove as
many rules as possible” and ergo rules that have the smallest impact on MAE are
removed first (think “spend the MAE budget conservatively”).

* Re-evaluate *every* remaining, non-default rule in each iteration.
* Delete the rule whose removal yields the *smallest* ΔMAE and still keeps the
  MAE ≤ `factor_max_mae_growth*mae_orig`.
* Stop when no rule satisfies that global bound.

Return the pruned model, the original MAE, and the final MAE.
"""
function compact(
    model,
    X,
    y;
    transform=identity,
    factor_max_mae_growth=1.01,
    verbosity=0,
)
    verbosity >= 10 &&
        @info "Model size before compaction: $(length(model.conditions))"

    N = length(y)
    # Pre-compute full matching matrix.
    M = Models.match(model, X)
    @assert size(M) == (N, length(model.conditions))
    ypred = transform(output_mean(model, X; matching_matrix=M))
    ae = abs.(y .- ypred)

    mae_orig = mean(ae)
    mae_limit = factor_max_mae_growth * mae_orig
    mae_curr = mae_orig

    # Greedy loop.
    while true
        # Index of rule to delete this round. 0 is not a valid index and is used
        # to signal “no rule found yet whose removal still satisfies the maximum
        # MAE growth”.
        k_best = 0
        # Smallest MAE increase so far.
        Δmae_best = Inf
        # Avoid recomputing this.
        ae_match_other_best = []
        model_best = model
        idx_notk_best = []
        idx_match_best = []

        # Never try to remove the last remaining rule.
        if length(model.conditions) <= 1
            break
        end

        # Scan all remaining, non-default rules.
        for k in eachindex(model.conditions)
            # Skip if rule is default.
            if model.conditions[k].isdefault
                continue
            end

            # Indices of data points matched by the currently considered rule.
            idx_match = findall(@view M[:, k])

            # Data points matched by the currently considered rule.
            X_match = @view X[:, idx_match]
            y_match = @view y[idx_match]

            # Errors of the full model at the data points matched by the currently
            # considered rule.
            ae_match = @view ae[idx_match]

            # Indices of rules except k. Could pre-allocate but due to changing
            # model sizes yields overly complicated maintenance. Allocation is
            # probably not the bottleneck here.
            idx_notk = collect(eachindex(model.conditions))
            deleteat!(idx_notk, k)

            # Build the rule set without the currently considered rule.
            # TODO Could improve performance by only considering rules that
            # match at least one of `idx_match` (i.e. only rules overlapping
            # with the currently considered rule)
            conds_other = @view model.conditions[idx_notk]
            lomos_other = @view model.local_models[idx_notk]
            model_other = typeof(model)(
                conds_other,
                lomos_other;
                x_min=model.x_min,
                x_max=model.x_max,
            )

            # Matching matrix of the other rules but only at the data points matched
            # by the currently considered rule.
            M_match_other = @view M[idx_match, idx_notk]

            # Predictions of the other rules but only at the data points matched by
            # the currently considered rule.
            ypred_match_other = transform(
                output_mean(
                    model_other,
                    X_match;
                    matching_matrix=M_match_other,
                ),
            )
            ae_match_other = abs.(y_match .- ypred_match_other)

            # Now, compute the MAE change we get from removing the rule. If the
            # rule were removed then `mae_curr = mae_curr + Δmae`.
            Δmae = sum(ae_match_other .- ae_match) / N

            # Rule matches nothing ⇒ safe to remove at zero cost.
            if isempty(idx_match)
                k_best, Δmae_best = k, 0.0
                ae_match_other_best = ae_match_other
                model_best = model_other
                idx_notk_best = idx_notk
                idx_match_best = idx_match
                break
            end

            if Δmae < Δmae_best && (mae_curr + Δmae) ≤ mae_limit
                k_best, Δmae_best = k, Δmae
                ae_match_other_best = ae_match_other
                model_best = model_other
                idx_notk_best = idx_notk
                idx_match_best = idx_match
            end
        end

        # No candidate rule satisfies the global bound ⇒ abort the loop.
        k_best == 0 && break

        # Remove the winning rule.
        model = model_best
        mae_curr += Δmae_best
        @show mae_curr
        ae[idx_match_best] .= ae_match_other_best
        M = @view M[:, idx_notk_best]
    end

    verbosity >= 10 &&
        @info "Model size after compaction: $(length(model.conditions))"

    return (; model, mae_orig, mae_new=mae_curr)
end

include("CompactionGA.jl")

end
