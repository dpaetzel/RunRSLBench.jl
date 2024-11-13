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

using AlgebraOfGraphics: AlgebraOfGraphics
using CSV: CSV
using Serialization

using RSLModels.Models: Model

export AOG,
    path_gencondsets,
    fpath_selection,
    fpath_tasks,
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

# Where the metadata CSV denoting the selection of condsets produced by the
# given parameters are stored.
function fpath_selection(jobid::String, seed, git)
    return datadir(
        "sims_pro",
        "analyse_gencondsets",
        savename("df_sel_final", (@dict jobid seed git), "csv"),
    )
end

function fpath_selection(jobids::Vector{String}, seed, git)
    let jobids = join(jobids, ",")
        datadir(
            "sims_pro",
            "analyse_gencondsets",
            savename("df_sel_final", (@dict jobids seed git), "csv"),
        )
    end
end

# `seedcs` is short for `seed_condset`.
function fpath_tasks(jobid::String, seedcs, seed, git)
    return datadir(
        "sims_pro",
        savename("gentasks", (@dict jobid seedcs seed git)),
    )
end

function fpath_tasks(jobids::Vector{String}, seedcs, seed, git)
    let jobids = join(jobids, ",")
        datadir(
            "sims_pro",
            savename("gentasks", (@dict jobids seedcs seed git)),
        )
    end
end

"""
Load the selected condsets for the given job ID, seed (used during selection)
and `gitdescribe()` info.
"""
function condsets(jobids, seed, git)
    # TODO Deduplicate this with code that saves it

    df = DataFrame(CSV.File(fpath_selection(jobids, seed, git)))
    # Fix types at least for the columns part of `csv_header_types_gencondsets`
    # (all other columns are not changed). Note that nicer things are probably
    # possible (e.g. using `CSV.File`'s `header` and `types` kwargs but ordering
    # of columns may not be what is expected and thus this seems to be the
    # safest and easiest approach).
    for (key, val) in pairs(csv_header_types_gencondsets)
        @transform! df $key = val.($key)
    end

    df[!, :condset] = @. deserialize(
        path_gencondsets(df.jobid) * "/condsets/" * df.sha * ".jls",
    )

    return df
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
