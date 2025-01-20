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
@reexport using TOML

using AlgebraOfGraphics: AlgebraOfGraphics
using CSV: CSV
using Random
using Serialization

using RSLModels.Models: Model, draw_data

export AOG,
    path_gencondsets,
    fpath_selection,
    fpath_tasks,
    getordraw_data,
    condsets,
    csv_header_types_gencondsets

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
    return datadir("sims", savename("gencondsets", Dict(:jobid => jobid)))
end

const dname_selection = "analyse_gencondsets"
const fname_selection = "selection"

# Where the metadata CSV denoting the selection of condsets produced by the
# given parameters are stored.
function fpath_selection(jobid::String, seed, git)
    return datadir(
        "sims_pro",
        dname_selection,
        savename(fname_selection, (@dict jobid seed git), "csv"),
    )
end

function fpath_selection(jobids::Vector{String}, seed, git)
    let jobids = join(jobids, ",")
        datadir(
            "sims_pro",
            dname_selection,
            savename(fname_selection, (@dict jobids seed git), "csv"),
        )
    end
end

# TODO Rename to fpath_dgps
# `seedcs` is short for `seed_condset`.
function fpath_tasks(jobid::String, seedcs, seed, git)
    return datadir(
        "sims_pro",
        "gendgps",
        savename("dgps", (@dict jobid seedcs seed git)),
    )
end

function fpath_tasks(jobids::Vector{String}, seedcs, seed, git)
    let jobids = join(jobids, ",")
        datadir(
            "sims_pro",
            "gendgps",
            savename("dgps", (@dict jobids seedcs seed git)),
        )
    end
end

# function getordraw_data(seed, dgp, N)
#     produce_or_load(
#         (@dict dgp seed N),
#         datadir("sims_pro", "datasets");
#         prefix="dataset",
#         suffix="jls",
#     ) do _
#         rng = Random.Xoshiro(seed)
#         return
#     end
# end

"""
If `git==nothing`, return the most recent selection (without condsets or DGPs).
"""
function selection(jobids, seed; git=nothing)
    # TODO Deduplicate this with code that saves it
    fpath = if isnothing(git)
        @warn "No Git commit specified, reading most recent condset selection"
        sort(
            # `join` prepends `$dname_selection` to each entry.
            readdir(datadir("sims_pro", dname_selection); join=true);
            by=x -> stat(x).mtime,
            rev=true,
        )[1]
    else
        fpath_selection(jobids, seed, git)
    end

    # Note that it holds that `parameters.seed == seed` and `parameters.jobids ≈
    # join(jobids, ",")`. If `!isnothing(git)`, then this shouldn't do anything.
    (_, parameters, _) = parse_savename(fpath)
    git = parameters["git"]

    df = DataFrame(CSV.File(fpath))
    # Fix types at least for the columns part of `csv_header_types_gencondsets`
    # (all other columns are not changed). Note that nicer things are probably
    # possible (e.g. using `CSV.File`'s `header` and `types` kwargs but ordering
    # of columns may not be what is expected and thus this seems to be the
    # safest and easiest approach).
    for (key, val) in pairs(csv_header_types_gencondsets)
        @transform! df $key = val.($key)
    end
    return (jobids, seed, git, df)
end

"""
Load the selected condsets for the given job ID, seed (used during selection)
and `gitdescribe()` info.
"""
function condsets(jobids; seed=1, git=nothing)
    (_, _, git, df) = selection(jobids, seed; git=git)

    df[!, :condset] = @. deserialize(
        path_gencondsets(df.jobid) * "/condsets/" * df.sha * ".jls",
    )

    return df
end

function dgps(jobids; seedcs=1, seed=2, git=nothing)
    # TODO Allow loading most recent DGPs in this case (i.e. based on Git from
    # DGPs and not on Git from condsets to avoid below error)
    (_, _, git, df) = selection(jobids, seedcs; git=git)

    try
        # Thanks, https://stackoverflow.com/a/53645744 .
        unzip(a) = map(x -> getfield.(a, x), fieldnames(eltype(a)))
        seeddgp, dgp_ = unzip(dgp.(Ref(jobids), seedcs, seed, git, df.sha))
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

function dgp(jobids, seedcs, seed, git, shacondset)
    dpath = fpath_tasks(jobids, seedcs, seed, git)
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
