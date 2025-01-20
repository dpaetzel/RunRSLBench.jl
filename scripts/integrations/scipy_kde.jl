using SciPy, UnicodePlots, Random
using CairoMakie
using MLJBase: CV, train_test_pairs
using ProgressMeter

"""
Note that the resulting function does not check whether the values you provide
to it respect the bounds (but results only make sense for values within the
bounds).
"""
function boundreflect(func, lower=zero(Float32), upper=one(Float32))
    function func_reflected(X)
        return func(X) .+
               # Add lower bound reflection.
               func(2 * lower .- X) .+
               # Add upper bound reflection.
               func(2 * upper .- X)
    end

    return func_reflected
end

"""
Hardcoded reflection for dyadic functions.

# Arguments

- `lower`: 2-dim vector or real that is repeated for each dimension.
- `upper`: 2-dim vector or real that is repeated for each dimension.
"""
function boundreflect2(func, lower=zeros(Float32, 2), upper=ones(Float32, 2))
    T = Float32
    if lower isa Real
        lower = repeat([lower], 2)
    end
    if upper isa Real
        upper = repeat([upper], 2)
    end
    function func_reflected(X)
        # Compute for each combination of dimensions `2*bound-x[i]`.
        #
        # Wherever there is a zero(T) we use a one(T) and whereever there is a
        # lower or upper, we use -one(T).
        #
        # This is obviously ugly and is probably not difficult to generalize to
        # n dimensions. But for plotting, we only ever use 1 or 2 so why should
        # I rn.
        return func(X) .+
               func(2 .* [lower[1]; zero(T)] .+ [-one(T); one(T)] .* X) .+
               func(2 .* [lower[1]; lower[2]] .+ [-one(T); -one(T)] .* X) .+
               func(2 .* [lower[1]; upper[2]] .+ [-one(T); -one(T)] .* X) .+
               func(2 .* [upper[1]; zero(T)] .+ [-one(T); one(T)] .* X) .+
               func(2 .* [upper[1]; lower[2]] .+ [-one(T); -one(T)] .* X) .+
               func(2 .* [upper[1]; upper[2]] .+ [-one(T); -one(T)] .* X) .+
               func(2 .* [zero(T); lower[2]] .+ [one(T); -one(T)] .* X) .+
               func(2 .* [zero(T); upper[2]] .+ [one(T); -one(T)] .* X)
    end

    return func_reflected
end

function _kde(data, bw, reflect, lower, upper)
    dims = size(data, 1)
    if reflect && dims == 1
        return boundreflect(
            SciPy.stats.gaussian_kde(data; bw_method=bw),
            lower,
            upper,
        )
    elseif reflect && dims == 2
        return boundreflect2(
            SciPy.stats.gaussian_kde(data; bw_method=bw),
            lower,
            upper,
        )
    else
        return SciPy.stats.gaussian_kde(data; bw_method=bw)
    end
end

"""
Compute a CV score for the given bandwidth on the data.

Note that data columns are assumed to correspond to observations.
"""
function _score(data, bw, nfolds, reflect, lower, upper)
    dims = size(data, 1)
    cv = CV(; nfolds=nfolds, shuffle=true)
    bw_score = 0.0
    for (idx_train, idx_test) in train_test_pairs(cv, eachindex(eachcol(data)))
        # Evaluate log likelihood.
        dens = _kde(view(data, :, idx_train), bw, reflect, lower, upper)
        bw_score += sum(log.(dens(view(data, :, idx_test))))
        bw_score /= length(idx_test)
    end
    return bw_score
end

"""
Only supports uni- and bivariate data right now but anything else is not that
plottable anyways.
"""
function kde(
    data;
    nfolds=20,
    reflect=true,
    nbandwidths=11,
    lower=zero(Float32),
    upper=one(Float32),
    showprogress=true,
)
    dims, n = size(data)

    # Scott's rule of thumb as defined in SciPy.
    #
    # https://github.com/statsmodels/statsmodels/blob/main/statsmodels/nonparametric/bandwidths.py#L27
    IQR = scotts = n^(-1 / (dims + 4))

    # Define the range of bandwidths to test around Scott's rule of thumb.
    bws = collect(LinRange(0.1 * scotts, 2 * scotts, nbandwidths))
    # Always eval Scott's.
    push!(bws, scotts)

    # Perform cross-validation and select the best bandwidth
    bw_score_best = -Inf
    bw_best = scotts
    @showprogress enabled = showprogress for bw in bws
        # TODO Reconsider whether we really want to reflect in CV-based param
        # opt as well
        bw_score = _score(data, bw, nfolds, reflect, lower, upper)
        if bw_score > bw_score_best
            bw_score_best = bw_score_best
            bw_best = bw
        end
    end

    return _kde(data, bw_best, reflect, lower, upper)
end

function grid(mins, maxs, nperdim)
    return reduce(
        hcat,
        [
            collect(t) for
            t in reduce(Iterators.product, LinRange.(mins, maxs, nperdim))
        ],
    )
end

function _test()
    @info "Testing 1D …"
    # Test in 1D.
    data = rand(1, 1000)
    X = LinRange(-1, 2, 1000)'

    dens = kde(data)
    scatter(X', dens(X))
    CairoMakie.save("plots/test_scipy_kde/scatter.pdf", current_figure())

    Main.@infiltrate

    @info "Testing 2D on rand …"
    # Test in 2D on uniformly distributed data.
    data = rand(2, 1000)
    X = grid([-1, -1], [2, 2], 100)
    dens = kde(data; lower=zeros(Float32, 2), upper=ones(Float32, 2))
    fig = Figure()
    ax = Axis(fig[1, 1])
    contourf!(ax, X[1, :], X[2, :], dens(X))
    scatter!(ax, data[1, :], data[2, :]; marker='+')
    # ax2 = Axis(fig[1, 2])
    # contourf!(ax2, X[1, :], X[2, :], reflectat2(dens)(X))
    ax3 = Axis3(fig[2, 1])
    surface!(ax3, X[1, :], X[2, :], dens(X))
    # ax4 = Axis3(fig[2, 2])
    # surface!(ax4, X[1, :], X[2, :], reflectat2(dens)(X))
    CairoMakie.save("plots/test_scipy_kde/contourf.pdf", fig)

    Main.@infiltrate

    @info "Testing 2D on randn …"
    # Test in 2D on normally distributed data.
    data = randn(2, 1000) .+ [0.5, 0.5]
    X = grid([-1, -1], [2, 2], 100)
    dens = kde(data)
    fig = Figure()
    ax = Axis(fig[1, 1])
    contourf!(ax, X[1, :], X[2, :], dens(X))
    scatter!(ax, data[1, :], data[2, :]; marker='+')
    # ax2 = Axis(fig[1, 2])
    # contourf!(ax2, X[1, :], X[2, :], reflectat2(dens)(X))
    ax3 = Axis3(fig[2, 1])
    surface!(ax3, X[1, :], X[2, :], dens(X))
    # ax4 = Axis3(fig[2, 2])
    # surface!(ax4, X[1, :], X[2, :], reflectat2(dens)(X))
    return CairoMakie.save("plots/test_scipy_kde/contourf2.pdf", fig)
end

function _test_reflect()
    # Show that point reflection behaves as expected in 2D.
    T = Float32
    x = [0.2f0; 0.3f0]
    lower = zero(T)
    upper = one(T)
    points = reduce(
        hcat,
        [
            x,
            (2 .* [lower; zero(T)] .+ [-one(T); one(T)] .* x),
            (2 .* [lower; lower] .+ [-one(T); -one(T)] .* x),
            (2 .* [lower; upper] .+ [-one(T); -one(T)] .* x),
            (2 .* [upper; zero(T)] .+ [-one(T); one(T)] .* x),
            (2 .* [upper; lower] .+ [-one(T); -one(T)] .* x),
            (2 .* [upper; upper] .+ [-one(T); -one(T)] .* x),
            (2 .* [zero(T); lower] .+ [one(T); -one(T)] .* x),
            (2 .* [zero(T); upper] .+ [one(T); -one(T)] .* x),
        ],
    )
    fig = Figure()
    ax = Axis(fig[1, 1])
    scatter!(ax, points[1, :], points[2, :])
    scatter!(ax, x[1], x[2])
    return CairoMakie.save("plots/test_scipy_kde/reflectpoint.pdf", fig)
end
