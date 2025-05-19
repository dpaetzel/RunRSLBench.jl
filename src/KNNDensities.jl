module KNNDensities

using AlgebraOfGraphics
using Makie
using Random
using Distributions
using Dictionaries: dictionary
using NearestNeighbors
AOG = AlgebraOfGraphics

@recipe(KNNDensity) do scene
    return Attributes(;
        rpoints=1,
        k=missing,
        kfactor=missing,
        marker='.',
        # This function receives the vector of densities and can e.g. apply a
        # log (by setting this to `x -> log.(x)`) but also use density
        # statistics to transform them.
        densitytransform=identity,
    )
end

function Makie.plot!(
    knnd::KNNDensity{<:Tuple{AbstractVector{<:Real},AbstractVector{<:Real}}},
)
    x = knnd[1][]
    y = knnd[2][]

    arr = copy(hcat(x, y)')

    rpoints = knnd.rpoints[]
    npoints = size(arr, 2)

    # The 0.0 in `Euclidean` is the rounding error that we're OK with in favour
    # of performance.
    kdtree = KDTree(arr, Euclidean(0.0); leafsize=20)

    # TODO Consider to get rid of Bernoulli and plot exact percentage of points
    # Choose points to plot with rate `rpoints`.
    points = arr[:, rand(Bernoulli(rpoints), npoints)]

    k = if ismissing(knnd.k[])
        Int(floor(sqrt(size(arr, 2))))
    else
        knnd.k[]
    end

    kfactor = if ismissing(knnd.kfactor[])
        1
    else
        knnd.kfactor[]
    end

    idx_nearest, distances_nearest =
        knn(kdtree, points, Int(floor(k * kfactor)))
    density = inv.(mean.(distances_nearest))

    scatter!(
        knnd,
        points[1, :],
        points[2, :];
        color=knnd.densitytransform[](density),
        marker=knnd.marker[],
        # Doesn't do anything, colorrange is always computed per scatter plot it
        # seems (I'm not sure yet how color ranges of AOG's `density`s work.)
        # colorrange=if knnd.fixcolorrange[]
        #     (minimum(density), maximum(density))
        # else
        #     MakieCore.automatic
        # end,
    )

    return nothing
end

function AOG.aesthetic_mapping(::Type{KNNDensity}, ::AOG.Normal, ::AOG.Normal)
    return dictionary([1 => AOG.AesX, 2 => AOG.AesY])
end

function _testknndensity()
    N = 500
    xy = randn(N, 2)

    knndensity(xy[:, 1], xy[:, 2])
    fname = "testknndensity.pdf"
    CairoMakie.save("plots/$fname", current_figure())

    return nothing
end

end # module KNNDensities
