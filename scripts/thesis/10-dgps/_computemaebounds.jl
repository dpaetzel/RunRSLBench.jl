using Combinatorics
using CompoundPeriods
using Dates
using MLJ
using ProgressMeter
using RSLModels.Models
using Random
using StatsBase
using TOML

using RunRSLBench.Experiments

function mae(ypred, y)
    return mean(abs.(ypred .- y))
end

function orderstat(v; α)
    # Compute order statistic of current batch (don't use `quantile`
    # for finer control).
    k = ceil(Int, α * length(v))
    # Go down one step to make MAE strictly smaller just to be on
    # the safe side.
    k_safe = max(1, k - 1)
    return v[k_safe]
end

# Past David used different names in the data files. ;_; For historical reasons,
# I'm sticking with those and thus have to do this name-based routing to get the
# actual sets.
function get_X_y_pred_dgp(data, datacategory)
    X = getproperty(data, if datacategory == "testdata"
        :X_test
    else
        :X
    end)
    y_pred_dgp = getproperty(data, if datacategory == "testdata"
        :y_test_pred_dgp
    else
        :y_pred_dgp
    end)
    return (; X, y_pred_dgp)
end

function mae_lbound(
    rng,
    dgp,
    mach_stdz,
    X::AbstractMatrix,
    y_pred_dgp;
    α=0.001,
    ε=1e-4,
    niter0=8_000,
    nitermax=1_000_000,
)
    # Precompute.
    M = Models.match(dgp, X)

    # Preallocate.
    ynew = Vector{eltype(X)}(undef, size(X, 2))

    # Collect data here. `maesprev` is the previous batch (i.e. the
    # concatenation of all batches) whereas `maes` is the current batch (batches
    # are used to monitor convergence).
    maesprev = []
    maes = []

    # Number of iterations to run until convergence is checked next.
    nbatch = ceil(Int, niter0 / 2)

    # Log starting time of while loop.
    tstart = now()

    out = NaN

    while true
        # Sample a new `y` vector.
        output!(rng, ynew, dgp, X; matching_matrix=M)

        # Compute MAE of the Bayes-optimal predictor/DGP median model. The
        # outputs of the DGP mean/median model was stored upon data
        # generation. Note that the DGP median model is the same as the DGP
        # mean model due to the output distribution for each input `x` being
        # normal.
        push!(maes, mae(y_pred_dgp, MLJ.transform(mach_stdz, ynew)))

        iter = length(maes)

        # Display progress of current batch. Note that this assumes that niter0
        # is divisible by 5.
        if mod(iter / nbatch * 100, 20) == 0
            @info "$iter/$nbatch = $(round(Int, iter/nbatch * 100)) % " *
                  "of current batch completed."
        end

        # If another batch was completed.
        if iter >= nbatch
            # In-place sort.
            sort!(maes)

            # If there is no previous batch yet, the current batch is the first
            # batch. Start a new batch of the same size.
            if isempty(maesprev)
                maesprev = maes
                maes = []
                continue
            end

            # Sanity check.
            @assert length(maes) == length(maesprev)

            lboundprev = orderstat(maesprev; α)
            lbound = orderstat(maes; α)
            Δ = abs(lbound - lboundprev)
            if Δ < ε || length(maesprev) + iter >= nitermax
                append!(maesprev, maes)
                sort!(maesprev)
                out = orderstat(maesprev; α)
                break
            else
                nbatch *= 2

                # Compute duration estimates.
                tdelta = now() - tstart
                tdeltatotal = Dates.Time(Dates.canonicalize(tdelta * 2))
                tdelta = Dates.Time(Dates.canonicalize(tdelta))
                @info "Still changes by Δ≈$(round(Δ; sigdigits=2)) ≥ $ε=ε, " *
                      "increasing sample size by $nbatch.\n" *
                      "So far, took $tdelta and we're at most at halftime.\n" *
                      "Will probably take as much at least once more for " *
                      "a total of $tdeltatotal."

                # Store current batch, start a new batch.
                append!(maesprev, maes)
                # Sorting is very important b/c `orderstat` doesn't sort!
                sort!(maesprev)
                maes = []

                # Sanity check.
                @assert length(maesprev) == nbatch
            end
        end

        if iter > nitermax
            error("did not converge within $nitermax iterations")
        end
    end

    tdelta = now() - tstart
    tdelta = Dates.Time(Dates.canonicalize(tdelta))
    @info "Completed after $tdelta."

    return out
end

function _computemaebounds(
    idxdgp;
    α=0.001,
    ε=1e-4,
    niter0=8_000,
    nitermax=1_024_001,
    # Git commit to copy results from if they exist instead of recomputing from
    # scratch.
    # "3971bbdebbd396bc46d8bfb7083367bbb372d0fe-dirty"
    reusegit=nothing,
)
    # For reproducibility, compute a seed by multiplying the DGP index by an
    # arbitrary but then fixed number.
    rng = Random.Xoshiro(idxdgp * 3813)

    (; dgp, dgpmeta) = loaddgp(idxdgp)
    @info "This is a DX=$(dgpmeta.DX) DGP."
    mach_stdz = loadstdz(dgpmeta)

    # Final results will be stored in this file.
    fpath = fpath_maelbounds(dgpmeta)

    if !isnothing(reusegit)
        fpath_reuse = fpath_maelbounds(dgpmeta; git=reusegit)
        if isfile(fpath_reuse)
            @info "Skipping $idxdgp, copying existing $fpath_reuse to $fpath …"
            cp(fpath_reuse, fpath)
            @info "Copied."
            return nothing
        end
    end

    # Collect results here.
    lbounds = Dict{String,Dict}()

    for (datacategory, datas) in [
        ("trainingdata", loadtrainingdata(dgpmeta)),
        ("testdata", loadtestdata(dgpmeta)),
    ]
        @info "Computing MAE bounds for $datacategory …"
        lbounds[datacategory] = Dict{String,Float64}()

        # Each individual dataset.
        for key in keys(datas)
            @info "Computing MAE bounds for $datacategory.$key …"
            data = datas[key]

            # Absurd ugliness but what can you do (see comment above
            # `get_X_y_pred_dgp`).
            (; X, y_pred_dgp) = get_X_y_pred_dgp(data, datacategory)

            out = mae_lbound(
                rng,
                dgp,
                mach_stdz,
                Matrix(X)',
                y_pred_dgp;
                α,
                ε,
                niter0,
                nitermax,
            )
            lbounds[datacategory][string(key)] = out
        end

        # Combinations of leave-one-dataset-out pooled datasets (this is the
        # scenario where one is used for training and the others are pooled for
        # validation).
        for ks in
            collect(combinations(collect(keys(datas)), length(datas) - 1))
            ks = sort(ks)
            label = join(ks, "∪")
            @info "Computing MAE bounds for $datacategory.$label …"

            # Absurd ugliness but what can you do (see comment above
            # `get_X_y_pred_dgp`).
            X_y_pred_dgp =
                [get_X_y_pred_dgp(datas[k], datacategory) for k in ks]
            X = reduce(vcat, [xy.X for xy in X_y_pred_dgp])
            y_pred_dgp = reduce(vcat, [xy.y_pred_dgp for xy in X_y_pred_dgp])

            out = mae_lbound(
                rng,
                dgp,
                mach_stdz,
                Matrix(X)',
                y_pred_dgp;
                α,
                ε,
                niter0,
                nitermax,
            )
            lbounds[datacategory][label] = out
        end
        @info "… done computing MAE bounds for $datacategory."
    end

    open(fpath, "w") do io
        return TOML.print(io, lbounds)
    end
    @info "Stored MAE bounds to $fpath ."

    return nothing
end
