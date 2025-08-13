"""
    hv(X, Y, x_nad, y_nad)

Computes the hypervolume indicator of the minimzation 2D Pareto front part of
the point set `zip(X, Y)`.

Assumes `(x_nad, y_nad)` is dominated by all `(X, Y)`.

# Arguments

- `X`: X-coordinates of the points
- `Y`: Y-coordinates of the points
- `x_nad`: X-coordinate of the nadir (reference) point
- `y_nad`: Y-coordinate of the nadir (reference) point

# Returns

- The hypervolume indicator value
"""
function hv(X, Y, x_nad, y_nad)
    XY = collect(zip(X, Y))
    domd = Plots.dominated(XY)

    front = XY[.!domd]
    return _hv(XY, x_nad, y_nad)
end

function _hv(XY, x_nad, y_nad)
    X = [xy[1] for xy in XY]
    Y = [xy[2] for xy in XY]
    return _hv(X, Y, x_nad, y_nad)
end

"""
    _hv(X, Y, x_nad, y_nad)

Calculate the hypervolume indicator for a 2D Pareto front.

Assumes
- minimization.
- `(x_nad, y_nad)` dominated by all `(X, Y)`.
- `(X, Y)` is a front (i.e. `(X, Y)` does not contain dominated points).

# Arguments

- `X::Vector{Float64}`: X-coordinates of the Pareto front points
- `Y::Vector{Float64}`: Y-coordinates of the Pareto front points
- `x_nad::Float64`: X-coordinate of the nadir (reference) point
- `y_nad::Float64`: Y-coordinate of the nadir (reference) point

# Returns

- The hypervolume indicator value
"""
function _hv(X, Y, x_nad, y_nad)
    n = length(X)
    @assert length(Y) == n "X and Y must have the same length"
    @assert n > 0 "At least one point is required"

    # Get indices that sort by x-coordinate (ascending, since minimization).
    indices = sortperm(X)

    # Use the sweep line algorithm.
    hypervolume = 0.0
    x_sorted = X[indices]
    y_sorted = Y[indices]

    # Calculate hypervolume using sweep line algorithm
    hypervolume = 0.0

    for (x_curr, x_next, y_curr) in zip(x_sorted, x_sorted[2:end], y_sorted)
        # Add rectangle area
        width = x_next - x_curr
        height = y_nad - y_curr
        hypervolume += width * height
    end

    # Handle the last point
    width = x_nad - x_sorted[end]
    height = y_nad - y_sorted[end]
    hypervolume += width * height

    return hypervolume
end

"""
The area between (x_ref, y_ref) and (x_nad, y_nad) that is not part of the
dominated hypervolume.

Assumes minimization.

Assumes (x_nad, y_nad) dominated by all (X, Y).

Assumes (x_ref, y_ref) dominate all of (X, Y).

Assumes this (X, Y) is a front (i.e. (X, Y) does not contain dominated points).
"""
function _hv_deficit(X, Y, x_ref, y_ref, x_nad, y_nad)
    @assert length(X) == length(Y)
    XY = sort(collect(zip(X, Y)))

    area = 0.0
    x_prev, y_prev = x_ref, y_nad
    for (x, y) in XY
        area += (x - x_prev) * (y_prev - y_ref)
        x_prev, y_prev = x, y
    end
    area += (x_nad - x_prev) * (y_prev - y_ref)
    return area
end

function test_hv_deficit()
    X = [2, 3, 4, 6]
    Y = [5, 4, 3, 2]
    x_ref = 1
    y_ref = 1
    x_nad = 15
    y_nad = 15
    @assert hv_deficit(X, Y, x_ref, y_ref, x_nad, y_nad) == 34

    # Screw up ordering.
    X = [3, 4, 2, 6]
    Y = [4, 3, 5, 2]
    x_ref = 1
    y_ref = 1
    x_nad = 15
    y_nad = 15
    @assert hv_deficit(X, Y, x_ref, y_ref, x_nad, y_nad) == 34

    println("✅ Passed!")

    return nothing
end
