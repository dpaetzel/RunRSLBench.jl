module Utils

using Arrow
using DataFrames
using MLFlowUtils
using StatsBase

export confirm,
    kendalls_w, prefixnt, prefixdict, readarrowartifact, searchrunsdf, @showall

macro showall(arg)
    return quote
        show(stdout, "text/plain", $(esc(arg)))
    end
end

function check_param(dict1, dict2, k; name1="dict1", name2="dict2")
    if dict1[k] != dict2[k]
        @error """Mismatch between $name1 and $name2 at param "$k"
        - $name1[$k] = $(dict1[k])
        - $name2[$k] = $(dict2[k])
        """
    end
end

function prefixnt(nt, prefix)
    return NamedTuple(Symbol("$prefix$k") => v for (k, v) in pairs(nt))
end

function prefixdict(dict, prefix)
    return Dict("$prefix$k" => v for (k, v) in pairs(dict))
end

"""
    readarrowartifact(userhost, artifact_uri, fname)

Given an artifact URI and SSH login information (supplied to the `ssh` as the
`user@host` info), try to copy the given file to a local temporary file using
SSH, interpret it as an mmapped Arrow file and return that as a `DataFrame`.

# Important security notice

We put `userhost` directly into the `ssh` command where `user@hostname` is
typically put. While Julia's handling of backtick stuff leads to some
sanitization, this is probably unsafe nevertheless, so *don't expose this*.
"""
function readarrowartifact(userhost, artifact_uri, fname)
    fpath = "$artifact_uri/$fname"

    # Check whether the file exist.
    if !success(`ssh $userhost "test -f $fpath"`)
        error("file does not exist on the remote server")
    end

    # Create a temporary file.
    path, io = mktemp()

    # Copy from the remote path.
    open(`ssh $userhost "cat $fpath"`) do ssh_io
        return write(io, ssh_io)
    end
    close(io)

    df = DataFrame(Arrow.Table(path))
    return df
end

function readarrowartifact(artifact_uri, fname)
    fpath = "$artifact_uri/$fname"
    return DataFrame(Arrow.Table(fpath))
end

function searchrunsdf(mlf, exp; kwargs...)
    runs = searchruns(mlf, exp; kwargs...)
    df = runs2df(runs)
    mapcols!(MLFlowUtils.parseth, df)
    return df
end

"""
    kendalls_w(scores::AbstractMatrix) -> Float64

Compute Kendall's W (tie-corrected) for `scores` given as n × m matrix:
- n = number of ranked objects,
- m = number of judges.

Lower score = better rank. Uses average ranks for ties. Returns NaN if
denominator is zero (e.g., all ties in all runs).

The usual tie correction is performed (see, e.g. (Siegel, 1956) (Nonparametric
statistics for the behavioral sciences)).
"""
function kendalls_w(scores::AbstractMatrix)
    n, m = size(scores)
    ranks = similar(scores, Float64)
    # Sum of tie corrections over runs.
    ΣT = 0.0

    # Go over all judges/runs and compute rankings.
    for j in 1:m
        # Lower score means lower rank by default.
        r = tiedrank(view(scores, :, j))
        ranks[:, j] .= r
        # Compute tie correction concisely by counting how often each rank
        # occurs and if more than once there is a tie.
        counts = countmap(r)
        for t in values(counts)
            if t > 1
                ΣT += t^3 - t
            end
        end
    end

    # Total rank given to each object.
    R = sum(ranks; dims=2)
    # Mean of the total ranks. (This is the same as `mean(R)` but faster to
    # compute.)
    R̄ = m * (n + 1) / 2
    # Sum of squared deviations from mean.
    S = sum((R .- R̄) .^ 2)

    # Denominator with tie correction.
    D = m^2 * (n^3 - n) - m * ΣT

    # Guard explicitly against certain numerical issues.
    if abs(D) < eps() * max(abs(12 * S), 1.0)
        return NaN
    else
        W = 12 * S / D
        # Just a Debug check.
        @assert 0 <= W <= 1 + sqrt(eps()) "W=$W out of bounds"
        return W
    end
end

"""
    kendalls_w(scores::NamedTuple) -> Float64

Passes through to `kendalls_w(scores::AbstractMatrix)`. Assumes that each
property name corresponds to one judge and all values are vectors of the same
length.
"""
function kendalls_w(scores::NamedTuple)
    return kendalls_w(reduce(hcat, values(scores)))
end

function confirm(prompt::String="Continue?"; default::Bool=true)
    options = default ? "Y/n" : "y/N"

    while true
        print("$prompt [$options]: ")
        response = chomp(readline())

        if isempty(response)
            return default
        end

        first_char = lowercase(first(response))
        if first_char == 'y'
            return true
        elseif first_char == 'n'
            return false
        else
            println("Please enter 'y' or 'n'")
        end
    end
end

end # module Utils
