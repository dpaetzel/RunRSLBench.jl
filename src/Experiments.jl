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
using Arrow
using CSV: CSV
using MLJ
using Random
using Serialization

using RSLModels.Models

export AOG,
    csv_header_types_gencondsets,
    fpath_dataset,
    fpath_dgps,
    fpath_fpaths,
    fpath_mach_stdz,
    fpath_selection,
    gendatasets,
    getdgps,
    loadtrainingdata,
    loadtestdata,
    loaddgp,
    path_gencondsets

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

function addgit(dict, git)
    if isnothing(git)
        tag!(dict)
    else
        dict[:gitcommit] = git
        dict
    end
    return dict
end

function fpath_dataset(name, dgp, dgpmeta, seed; git=nothing)
    return datadir(
        "10-dgps",
        "datasets",
        savename(
            name,
            addgit(
                Dict(
                    pairs((;
                        dgpmeta.seeddgp,
                        gitdgp=dgpmeta.git,
                        dgpmeta.sha_condset,
                        seed,
                    )),
                ),
                git,
            ),
            "arrow";
            connector="__",
        ),
    )
end

function fpath_mach_stdz(dgp, dgpmeta; git=nothing)
    return datadir(
        "10-dgps",
        "datasets",
        savename(
            "mach_stdz",
            addgit(
                Dict(
                    pairs((;
                        dgpmeta.seeddgp,
                        gitdgp=dgpmeta.git,
                        dgpmeta.sha_condset,
                    )),
                ),
                git,
            ),
            "jls";
            connector="__",
        ),
    )
end

function fpath_fpaths(dgp, dgpmeta; git=nothing)
    return datadir(
        "10-dgps",
        "datasets",
        savename(
            "fpaths",
            addgit(
                Dict(
                    pairs((;
                        dgpmeta.seeddgp,
                        gitdgp=dgpmeta.git,
                        dgpmeta.sha_condset,
                    )),
                ),
                git,
            ),
            "jls";
            connector="__",
        ),
    )
end

function getdgps(; shuffle=false)
    # 648728 was run on 2025-01-09.
    # 673560 was run on 2025-03-07.
    jobid = "673560"
    # A selection was made at Git commit
    # 0d7e7ae4d09e742f23b34394b678b57761fb2576-dirty on 2025-01-20.
    # A selection was made at Git commit
    # bd58121b3e3029ce5099205123193721adb130f4-dirty on 2025-03-11.
    git = "bd58121b3e3029ce5099205123193721adb130f4-dirty"
    seedcs = 1
    seeddgp = 2
    dgps, git_dgps =
        Experiments.dgps(jobid; seedcs=seedcs, seed=seeddgp, git=git)
    if shuffle
        dgps = dgps[shuffle(1:nrow(dgps)), :]
    else
        sort!(dgps, [:DX, :rate_coverage_min, :K, :rate_overlap])
    end
    return (; dgps, git_dgps)
end

function loaddgp(idx_dgp; shuffledgps=false)
    # Load the DGP.
    (; dgps, git_dgps) = getdgps(; shuffle=shuffledgps)
    row_dgp = dgps[idx_dgp, :]
    @info "Loading DGP with index $idx_dgp …"
    return loaddgp(row_dgp, git_dgps)
end

function loaddgp(row_dgp::DataFrameRow, git_dgps::String)
    dgp = row_dgp.dgp

    # Brace yourself for some ugly code.
    dgpmeta = Dict(pairs(row_dgp))
    delete!(dgpmeta, :dgp)
    dgpmeta[:sha_condset] = dgpmeta[:sha]
    delete!(dgpmeta, :sha)
    dgpmeta[:git] = git_dgps
    dgpmeta = NamedTuple(dgpmeta)

    @info "Using DGPs from selection at Git commit $git_dgps."
    @info "DGP corresponds to condset with SHA $(dgpmeta.sha_condset)."
    return (; dgp, dgpmeta)
end

function gendatasets(dgp, ntrain, ntest, seeddata_start, seeddatas_test_offset)
    @info "⏳ Generating $ntrain training and $ntest test datas sets " *
          "for DGP with DX=$(dimensions(dgp)) …"
    seeddatas = seeddata_start:(seeddata_start + ntrain - 1)
    # Make sure used seeds do not overlap.
    seeddata_test_start = seeddatas[end] + seeddatas_test_offset
    seeddatas_test = seeddata_test_start:(seeddata_test_start + ntest - 1)
    datas_unstdz =
        [(s, Models.drawdata(Random.Xoshiro(s), dgp)) for s in seeddatas]
    datas_unstdz_test =
        [(s, Models.drawdata(Random.Xoshiro(s), dgp)) for s in seeddatas_test]
    N = size(datas_unstdz[1][2][1], 2)

    # We standardize everything with the pooled training data.
    y_pooled_unstdz = reduce(vcat, [y for (_, (_, y, _)) in datas_unstdz])
    mach_stdz = machine(Standardizer(), y_pooled_unstdz)
    MLJ.fit!(mach_stdz; verbosity=0)

    datas = []
    for (s, (X, y, M)) in datas_unstdz
        local y_stdz = MLJ.transform(mach_stdz, y)
        push!(datas, (s, (X, y_stdz, M)))
    end
    datas_test = []
    for (s, (X, y, M)) in datas_unstdz_test
        local y_stdz = MLJ.transform(mach_stdz, y)
        push!(datas_test, (s, (X, y_stdz, M)))
    end
    @info "✅ Generated datasets, final N is $N."

    @info "⏳ Evaluating DGP MAE and RMSE on test datasets …"
    preds_dgp = Dict()
    for (seedtest, (X_test, y_test, _)) in datas_test
        y_test_pred_dgp = output_mean(dgp, X_test)
        # Have to apply the standardization transformation to unstandardized DGP
        # outputs.
        y_test_pred_dgp_stdz = MLJ.transform(mach_stdz, y_test_pred_dgp)
        preds_dgp[seedtest] = y_test_pred_dgp_stdz
    end
    @info "✅ Evaluated DGP MAE and RMSE on test datasets."

    # The standardizer is returned as well just in case it is required in the
    # end (e.g. if at a later stage output from the DGP is produced, it has to
    # be transformed before being on the same scale as the datasets).
    #
    # `serializable` is required because the machine otherwise contains training
    # data etc. which may be not very stable. The machine can be made usable
    # again using `restore!`. See
    # https://juliaai.github.io/MLJ.jl/dev/machines/#Using-an-arbitrary-serializer
    #
    # MLJ.transform(
    #     restore!(serializable(mach_stdz)),
    #     datas_unstdz_test[1][2][2],
    # ) == datas_test[1][2][2]
    #
    # Note that, unfortunately, `serializable(mach_stdz) !=
    # serializable(mach_stdz)` which means that to test determinism, we have to
    # compare as
    #
    # (@delete gendatasets(loaddgp(1)[1], 3, 3, 100, 1000).mach_stdz) ==
    # (@delete gendatasets(loaddgp(1)[1], 3, 3, 100, 1000).mach_stdz)
    return (; datas, datas_test, preds_dgp, mach_stdz=serializable(mach_stdz))
end

"""
`name` should probably always be one of `"trainingdata"` or `"testdata"`.
"""
function loaddatapaths(name, dgp, dgpmeta)
    # This was the commit at which the datasets where created.
    git = "1b44619ab0ab52031621c807c0866699a3c792d5"

    (; dgpmeta, fpaths) = deserialize(fpath_fpaths(dgp, dgpmeta; git))
    return replace.(fpaths[name], r"^.*/RunRSLBench.jl/" => "")
end

function loadtrainingdata(dgp, dgpmeta)
    fpaths = loaddatapaths("trainingdata", dgp, dgpmeta)
    # parse_savename does not support more-than-one character connectors.
    # parse_savename(fpaths[1]; connector="__")
    datas = Dict()
    for fpath in fpaths
        fname, ext = splitext(basename(fpath))
        name, params... = split(fname, "__")
        params = Dict(split(param, '='; limit=2) for param in params)
        seed = parse(Int, params["seed"])
        df = DataFrame(Arrow.Table(fpath))
        X = @select df Not(:y)
        y = copy(df.y)
        datas[seed] = (; X, y)
    end
    return datas
end

function loadtestdata(dgp, dgpmeta)
    fpaths = loaddatapaths("testdata", dgp, dgpmeta)
    datas = Dict()
    for fpath in fpaths
        fname, ext = splitext(basename(fpath))
        name, params... = split(fname, "__")
        params = Dict(split(param, '='; limit=2) for param in params)
        seed = parse(Int, params["seed"])
        df = DataFrame(Arrow.Table(fpath))
        X_test = @select df Not(r"^y")
        y_test = df.y
        y_test_pred_dgp = df.y_pred_dgp
        datas[seed] = (; X_test, y_test, y_test_pred_dgp)
    end
    return datas
end

end # module
