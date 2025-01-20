"""
Specifies default packages and interface used when conducting experiments (e.g.
how and where results are stored when MLflow is not used etc.).
"""
module Experiments

using Reexport

@reexport using CairoMakie
@reexport using DataFrames
@reexport using DataFramesMeta
@reexport using DrWatson
@reexport using ProgressMeter
@reexport using TOML

using AlgebraOfGraphics: AlgebraOfGraphics
using CSV: CSV
using Random
using Serialization

using RSLModels.Models: Model, draw_data

export AOG,
    path_gencondsets, fpath_selection, fpath_dgps, csv_header_types_gencondsets

const AOG = AlgebraOfGraphics

# FIXME Throws ERROR: Method overwriting is not permitted during Module
# precompilation. Use `__precompile__(false)` to opt-out of precompilation.
# TODO These don't seem to be required?!
# __precompile__(false)
# TODO Maybe using __init__() somehow may help?
# function DrWatson._wsave(filename, fig::Figure, args...; kwargs...)
#     return CairoMakie.save(filename, fig)
# end
#
# function DrWatson._wsave(filename, df::DataFrame, args...; kwargs...)
#     return CSV.write(filename, df)
# end
#
# function DrWatson._wsave(filename, model::Model, args...; kwargs...)
#     return serialize(filename, model)
# end

# Where the output of `gencondsets.jl` for the given job ID is stored.
function path_gencondsets(jobid)
    return datadir(
        "10-dgps",
        "gencondsets",
        savename("gencondsets", Dict(:jobid => jobid)),
    )
end

function path_gencondsets(jobid::AbstractArray)
    return error("Only a single JobID is supported here")
end

const dname_selection = "selection"
const fname_selection = "selection"
const dpath_selection = datadir("10-dgps", "gendgps", dname_selection)

# Where the metadata CSV denoting the selection of condsets produced by the
# given parameters are stored.
function fpath_selection(jobid::String, seed, git)
    return dpath_selection *
           "/" *
           savename(fname_selection, (@dict jobid seed git), "csv")
end

# `seedcs` is short for `seed_condset`.
function fpath_dgps(jobid::String, seedcs, seed, git)
    return datadir(
        "10-dgps",
        "gendgps",
        "dgps",
        savename("dgps", (@dict jobid seedcs seed git)),
    )
end

function readgencondsets(jobid; dropcensored=true, verbosity=0)
    path = path_gencondsets(jobid)
    df = if isdir(path)
        combined_df = DataFrame()

        fnames = filter(path .* "/" .* readdir(path)) do fpath
            return isfile(fpath) && endswith(fpath, ".csv")
        end
        if verbosity > 0
            @info "Loading $(length(fnames)) CSV files from directory \"$path\" …"
        end
        @showprogress desc = "Loading CSVs …" enabled = verbosity > 9 for f in
                                                                          fnames
            fpath = joinpath(path, f)
            df = DataFrame(
                CSV.File(
                    fpath;
                    header=collect(keys(csv_header_types_gencondsets)),
                    types=collect(values(csv_header_types_gencondsets)),
                ),
            )
            combined_df = vcat(combined_df, df)
        end

        if verbosity > 0
            @info "Loaded $(length(fnames)) CSV files from directory \"$path\"."
        end
        combined_df
    else
        error("readgencondsets: Provided path is not a directory: $path")
    end

    # When generating the data for this, we cancel trials at some number of
    # rules to not waste time with configurations that we're not interested in.
    # We can filter these based on whether the coverage condition is fulfilled
    # (if we cancel early, the coverage condition is not yet fulfilled).
    # Filtering these out may of course result in some of the configurations
    # having less trials than others. This could be done more elegantly but
    # fully serves our purpose for now.
    if dropcensored
        nrow_before = nrow(df)
        df = df[df.rate_coverage .>= df.rate_coverage_min, :]
        if verbosity > 0
            @info "Dropped $(nrow_before - nrow(df)) data points due to " *
                  "censoring, i.e. `rate_coverage` not achieving " *
                  "`rate_coverage_min` (before: $nrow_before, after: " *
                  "$(nrow(df)))."
        end
    end

    return df
end

function selection(jobid, seed; git)
    fpath = fpath_selection(jobid, seed, git)

    df = DataFrame(CSV.File(fpath))
    # Fix types at least for the columns part of `csv_header_types_gencondsets`
    # (all other columns are not changed). Note that nicer things are probably
    # possible (e.g. using `CSV.File`'s `header` and `types` kwargs but ordering
    # of columns may not be what is expected and thus this seems to be the
    # safest and easiest approach).
    for (key, val) in pairs(csv_header_types_gencondsets)
        @transform! df $key = val.($key)
    end
    return df
end

"""
Load the selected condsets for the given job ID, seed (used during selection)
and `gitdescribe()` info.
"""
function selectedcondsets(jobid; seed=1, git)
    df = selection(jobid, seed; git=git)

    df[!, :condset] = @. deserialize(
        path_gencondsets(jobid) * "/condsets/" * df.sha * ".jls",
    )

    return df
end

function dgps(jobid; seedcs=1, seed=2, git)
    df = selection(jobid, seedcs; git=git)

    try
        # Thanks, https://stackoverflow.com/a/53645744 .
        unzip(a) = map(x -> getfield.(a, x), fieldnames(eltype(a)))
        seeddgp, dgp_ = unzip(dgp.(jobid, seedcs, seed, git, df.sha))
        df[!, :seeddgp] = seeddgp
        df[!, :dgp] = dgp_
    catch e
        @error "`gendgps.jl` did probably not run to completion " *
               "(condsets where selected but not all DGPs created or you " *
               "did a condset selection but did not create DGPs from it)"
        rethrow()
    end

    return df, git
end

function dgp(jobid, seedcs, seed, git, shacondset)
    dpath = fpath_dgps(jobid, seedcs, seed, git)
    # This is one of the most ugliest pieces of code ever written. It is
    # necessary because we store the `dgpseed` alongside the `shacondset` in the
    # file name and can thus not simply select the file to load by `shacondset`
    # without explicitly ignoring `dgpseed`.
    entries = parse_savename.(filter(readdir(dpath)) do fname
        # `parse_savename` cannot deal with the backup files created by
        # `safesave`.
        return !occursin(r"_#[0-9]+.jls", fname)
    end)
    entry = filter(entries) do entry
        return entry[2]["shacondset"] == shacondset
    end
    # There should only ever be a single entry by now.
    entry = entry[1]
    return entry[2]["seeddgp"], deserialize(dpath * "/" * savename(entry...))
end

# TODO Sync with gencondsets/_gencondsets
const csv_header_types_gencondsets::NamedTuple = (;
    DX=Int,
    rate_coverage_min=Float32,
    rate_coverage=Float32,
    K=Int,
    volume_mean=Float32,
    volume_var=Float32,
    rate_overlap=Float32,
    mean_beta=Float32,
    rate_var_beta=Float32,
    spread_min=Float32,
    a=Float32,
    b=Float32,
    sha=String,
)

end # module
