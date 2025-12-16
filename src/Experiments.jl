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
@reexport using MLFlowUtils
@reexport using ProgressMeter
@reexport using TOML

using AlgebraOfGraphics: AlgebraOfGraphics
using Arrow
using CSV: CSV
using Dates
using LibPQ
using MLJ
using Random
using Serialization
using StatsBase

using RSLModels.AbstractModels
using RSLModels.Models
import RSLModels.Models.Serialization: deserializemodel

export AOG,
    csv_header_types_gencondsets,
    fpath_dataset,
    fpath_dgps,
    fpath_fpaths,
    fpath_mach_stdz,
    fpath_selection,
    fpath_maelbounds,
    gendatasets,
    getdgps,
    hpo_dgps,
    hpo_dgp,
    loadtrainingdata,
    loadtestdata,
    loadstdz,
    loaddgp,
    loadfinals,
    loadhpo,
    loadmaelbounds,
    loadrundgp,
    loadorfetchdata,
    loadorfetchusable,
    loadorfetchfilter,
    fetchhistories,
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

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    @warn "Reconsider to not serialize (this is not future proof!)"
    return serialize(filename, nt)
end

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

const fpath_dftop = datadir(
    "20-algorithms",
    "analyse_hpo",
    savename("dftopconfs", (;), "arrow"),
)

function readgencondsets(
    path::String;
    dropcensored=true,
    verbosity=0,
    endings=[".csv"],
)
    if isdir(path)
        combined_df = DataFrame()

        fnames = filter(path .* "/" .* readdir(path)) do fpath
            return isfile(fpath) && any(endswith.(Ref(fpath), endings))
        end
        if verbosity > 0
            @info "Loading $(length(fnames)) CSV files from directory \"$path\" …"
        end
        @showprogress desc = "Loading CSVs …" enabled = verbosity > 9 for f in
                                                                          fnames
            fpath = joinpath(path, f)
            df = readgencondsets(fpath; dropcensored, verbosity=verbosity - 1)
            combined_df = vcat(combined_df, df)
        end

        if verbosity > 0
            @info "Loaded $(length(fnames)) CSV files from directory \"$path\"."
        end

        return combined_df

    elseif isfile(path)
        df = DataFrame(
            CSV.File(
                path;
                header=collect(keys(csv_header_types_gencondsets)),
                types=collect(values(csv_header_types_gencondsets)),
            ),
        )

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
    else
        try
            parse(Int, path)
        catch
            @warn "Assuming you gave me a JobID but it might not be one:" *
                  "$path\n" *
                  "The directory may not (yet?) exist?"
        end
        # Assume it's a JobID.
        path = path_gencondsets(path)
        return readgencondsets(path; dropcensored, verbosity, endings)
    end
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
    entries =
        parse_savename.(
            filter(readdir(dpath)) do fname
                # Have to filter for json files because earlier jls files were
                # created and they may lie besides the json files.
                #
                # `parse_savename` cannot deal with the backup files created by
                # `safesave`, they are removed by the 2nd predicate.
                return endswith(fname, r"\.json") &&
                       !occursin(r"_#[0-9]+\.json$", fname)
            end
        )
    entry = filter(entries) do entry
        return entry[2]["shacondset"] == shacondset
    end
    # There should only ever be a single entry by now.
    entry = only(entry)

    model = open(dpath * "/" * savename(entry...)) do io
        return deserializemodel(io)
    end
    return (entry[2]["seeddgp"], model)
end

# TODO Sync with gencondsets/_gencondsets
const csv_header_types_gencondsets::NamedTuple = (;
    DX=Int,
    rate_coverage_min=Float64,
    rate_coverage=Float64,
    K=Int,
    volume_mean=Float64,
    volume_var=Float64,
    rate_overlap=Float64,
    mean_beta=Float64,
    rate_var_beta=Float64,
    spread_min=Float64,
    a=Float64,
    b=Float64,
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

function fpath_fpaths(dgpmeta; git=nothing)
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

function fpath_maelbounds(dgpmeta; git=nothing)
    return datadir(
        "10-dgps",
        "datasets",
        savename(
            "maelbounds",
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
            "toml";
            connector="__",
        ),
    )
end

# A selection was made at Git commit
# 0d7e7ae4d09e742f23b34394b678b57761fb2576-dirty on 2025-01-20.
# A selection was made at Git commit
# bd58121b3e3029ce5099205123193721adb130f4-dirty on 2025-03-11.
# A selection was made at Git commit
# 2e8b2da35fc8864b4abded6c5f90448e646515ec-dirty on 2025-06-03.
# A selection was made at Git commit
# f153e16698359a8b02cdc071d0a007fb8f5ceb26-dirty on 2025-06-14.
# A selection was made at Git commit
# 032a46a878e22a27dc38926e9ad77c2f75bf8262-dirty on 2025-06-26.
const gitdgps = "032a46a878e22a27dc38926e9ad77c2f75bf8262-dirty"

# 648728 was run on 2025-01-09.
# 673560 was run on 2025-03-07.
# 704035 was run on 2025-05-15.
# 729647 was run on 2025-06-13.
# 730115 was run on 2025-06-25.
const jobiddgps = "730115"

function getdgps(; shuffle=false, jobid=jobiddgps, git=gitdgps, inclK20=false)
    seedcs = 1
    seeddgp = 2
    dgps, git_dgps =
        Experiments.dgps(jobid; seedcs=seedcs, seed=seeddgp, git=git)

    if !inclK20
        @rsubset! dgps :K != 20
    end

    if shuffle
        dgps = dgps[shuffle(1:nrow(dgps)), :]
    else
        sort!(dgps, [:DX, :rate_coverage_min, :K, :rate_overlap])
    end
    return (; dgps, git_dgps)
end

function loaddgp(idx_dgp; shuffledgps=false, inclK20=false)
    # Load the DGP.
    (; dgps, git_dgps) = getdgps(; shuffle=shuffledgps, inclK20)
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

"""
Load the DGP that the run stored in that `DataFrameRow` was trying to solve.
"""
function loadrundgp(row)
    DX, rate_coverage_min, K, sha_condset, seeddgp = row[[
        "params.dgp." * k for
        k in ["DX", "rate_coverage_min", "K", "sha_condset", "seeddgp"]
    ]]
    (dfdgps, gitdgps) = getdgps()
    rowdgp = @chain dfdgps begin
        @rsubset :DX == DX &&
                 :rate_coverage_min == rate_coverage_min &&
                 :K == K &&
                 :sha == sha_condset &&
                 :seeddgp == seeddgp
        only
    end
    return loaddgp(rowdgp, gitdgps)
end

"""
`small` specifies whether to use the small dataset sizes based on K<10.
"""
function gendatasets(
    dgp,
    ntrain,
    ntest,
    seeddata_start,
    seeddatas_test_offset;
    small=true,
)
    @info "⏳ Generating $ntrain training and $ntest test datas sets " *
          "for DGP with DX=$(dimensions(dgp)) …"
    seeddatas = seeddata_start:(seeddata_start + ntrain - 1)
    # Make sure used seeds do not overlap.
    seeddata_test_start = seeddatas[end] + seeddatas_test_offset
    seeddatas_test = seeddata_test_start:(seeddata_test_start + ntest - 1)
    datas_unstdz = [
        (s, Models.drawdata(Random.Xoshiro(s), dgp; small)) for s in seeddatas
    ]
    datas_unstdz_test = [
        (s, Models.drawdata(Random.Xoshiro(s), dgp; small)) for
        s in seeddatas_test
    ]
    N = size(datas_unstdz[1][2][1], 2)

    # We standardize everything with the pooled training data.
    y_pooled_unstdz = reduce(vcat, [y for (_, (_, y, _)) in datas_unstdz])
    mach_stdz = machine(Standardizer(), y_pooled_unstdz)
    MLJ.fit!(mach_stdz; verbosity=0)

    datas = []
    for (s, (X, y, M)) in datas_unstdz
        local y_stdz = MLJ.transform(mach_stdz, y)
        # Do DGP predictions on the dataset.
        y_pred_dgp = output_mean(dgp, X)
        # Have to apply the standardization transformation to unstandardized DGP
        # outputs.
        y_pred_dgp = MLJ.transform(mach_stdz, y_pred_dgp)
        push!(datas, (s, (X, y_stdz, M, y_pred_dgp)))
    end
    datas_test = []
    for (s, (X, y, M)) in datas_unstdz_test
        local y_stdz = MLJ.transform(mach_stdz, y)
        # Do DGP predictions on the dataset.
        y_pred_dgp = output_mean(dgp, X)
        # Have to apply the standardization transformation to unstandardized DGP
        # outputs.
        y_pred_dgp = MLJ.transform(mach_stdz, y_pred_dgp)
        push!(datas_test, (s, (X, y_stdz, M, y_pred_dgp)))
    end
    @info "✅ Generated datasets, final N is $N."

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
    return (; datas, datas_test, mach_stdz=serializable(mach_stdz))
end

"""
    loaddatapaths(name, dgp, dgpmeta)

Deprecated, legacy access to data paths.
"""
function loaddatapaths(name, dgp, dgpmeta)
    @warn "loaddatapaths(name, dgp, dgpmeta) is deprecated, passing through " *
          "to loaddatapaths(name, dgpmeta)"
    return loaddatapaths(name, dgpmeta)
end

"""
    loaddatapaths(name, dgpmeta; small=true)

`name` should probably always be one of `"trainingdata{,_small}"` or
`"testdata{,_small}"`.

`small` indicates whether we're loading small dataset or big datasets for that
DGP. See the manuscript. This distinction is necessary at this point because
small and big datasets were created at different commits (I could alternatively
parse the `name` for the `"_small"` suffix but let's keep it simple).
"""
function loaddatapaths(name, dgpmeta; small=true)
    git = if !small
        # This was the commit at which the latest big datasets where created (on
        # 2025-06-04).
        # git = "be949ed4eaf4b0550595cf6d84647ff48da62fe9-dirty"
        # This was the commit at which the latest big datasets where created (on
        # 2025-06-11).
        # git = "e64bcf33d83f57be3b6ba4b62a731f3cb5ee689a"
        # This was the commit at which the latest big datasets where created (on
        # 2025-06-26).
        "d2708437332bfbe642e0b47447baa9aa56c2e715"
    else
        # This was the commit at which the latest small datasets where created (on
        # 2025-10-16).
        # "87fd74f68436642de271351fa5a4ebad6a021f16"
        # This was the commit at which the latest small datasets where created (on
        # 2025-10-28).
        "66f1024c9e59a69e78f21221b2cfabe97c11c5da"
    end

    (; dgpmeta, fpaths) = deserialize(fpath_fpaths(dgpmeta; git))
    return replace.(fpaths[name], r"^.*/RunRSLBench.jl/" => "")
end

"""
    loadtrainingdata(dgp, dgpmeta)

Deprecated, legacy access to training datasets.
"""
function loadtrainingdata(dgp, dgpmeta)
    @warn "loadtrainingdata(dgp, dgpmeta) is deprecated, passing through " *
          "to loadtrainingdata(dgpmeta)"
    return loadtrainingdata(dgpmeta)
end

"""
    loadtrainingdata(dgpmeta; small=true)

```
julia> loadtrainingdata(loaddgp(1).dgpmeta)
```
"""
function loadtrainingdata(dgpmeta; small=true)
    suffix = if small
        "_small"
    else
        ""
    end
    fpaths = loaddatapaths("trainingdata$suffix", dgpmeta; small)
    # parse_savename does not support more-than-one character connectors.
    # parse_savename(fpaths[1]; connector="__")
    datas = Dict()
    for fpath in fpaths
        fname, ext = splitext(basename(fpath))
        name, params... = split(fname, "__")
        params = Dict(split(param, '='; limit=2) for param in params)
        seed = parse(Int, params["seed"])
        df = DataFrame(Arrow.Table(fpath))
        X = @select df Not(r"^y")
        y = df.y
        y_pred_dgp = df.y_pred_dgp
        datas[seed] = (; X, y, y_pred_dgp)
    end
    return datas
end

function loadtestdata(dgpmeta; small=true)
    suffix = if small
        "_small"
    else
        ""
    end
    fpaths = loaddatapaths("testdata$suffix", dgpmeta; small)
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

function loadstdz(dgpmeta; small=true)
    suffix = if small
        "_small"
    else
        ""
    end
    fpath = only(loaddatapaths("mach_stdz$suffix", dgpmeta; small))
    mach_stdz = deserialize(fpath)
    return restore!(serializable(mach_stdz))
end

"""
    loadorfetchdata(mlf, jobid; expname, reload=false)
    loadorfetchdata(mlf, jobids; expname, reload=false)

Load all completed runs of that experiment having those Slurm JobIDs (a single
one or a vector).

Cache the result of querying MLflow, return that cached result next time, unless
`reload=true`.
"""
function loadorfetchdata(mlf, jobid; expname, reload=false)
    @warn "Use loadorfetchusable instead"
    @info "Loading data for JobID=$jobid …"
    fpath = datadir(
        "20-algorithms",
        "loadorfetchdata",
        savename("mlfrunsdf", (; jobid=String(jobid)), "jls"),
    )
    (; mlfruns, df) = if !reload && isfile(fpath)
        @info "Deserializing existing DataFrame from $fpath …"
        deserialize(fpath)
    else
        if reload
            @info "Reload requested, loading afresh from MLflow …"
        else
            @info "Serialized DataFrame not found, loading afresh from MLflow …"
        end
        mlfexp = getexperiment(mlf, expname)
        mlfruns = searchruns(
            mlf,
            mlfexp;
            filter="attributes.run_name LIKE \"$(jobid)_%\" AND attributes.status = \"FINISHED\"",
        )
        # If the search did not yield anything, do not use Slurm notation with
        # suffixed _<ARRAY_TASK_ID>.
        if isempty(mlfruns)
            @warn "JobID not found, trying it literal (now assuming not run via Slurm)"
            mlfruns = searchruns(
                mlf,
                mlfexp;
                filter="attributes.run_name LIKE \"$(jobid)\" AND attributes.status = \"FINISHED\"",
            )
        end
        @info "Loaded $(length(mlfruns)) runs from JobID=$jobid."
        df = runs2df(mlfruns)
        nt = (; mlfruns, df)
        safesave(fpath, nt)
        nt
    end
    return (; mlfruns, df)
end

function Experiments.loadorfetchdata(
    mlf,
    jobids::Vector;
    expname,
    reload=false,
)
    @warn "Use loadorfetchusable instead"
    dfall = DataFrame()
    mlfrunsall = []
    for jobid in jobids
        (; mlfruns, df) = loadorfetchdata(mlf, jobid; expname, reload)
        append!(dfall, df; cols=:union)
        append!(mlfrunsall, mlfruns)
    end
    return (; mlfruns=mlfrunsall, df=dfall)
end

"""
`max_results` is a misnomer since we fetch all the results but in batches of
2000 per POST to the MLflow API.
"""
function loadorfetchusable(mlf, expname; reload=false, max_results=2000)
    @warn "Consider to use loadhpo/directly access the database instead!"
    sleep(1)

    @info "Loading usable data for experiment $expname  …"
    fpath_mlfruns = datadir(
        "20-algorithms",
        "loadorfetchusable",
        savename("mlfruns", (; expname), "jls"),
    )
    # Write DataFrame to Arrow for future proof-ness.
    fpath_df = datadir(
        "20-algorithms",
        "loadorfetchusable",
        savename("df", (; expname), "arrow"),
    )
    df = if !reload && isfile(fpath_df)
        @info "Deserializing existing DataFrame from $fpath_df …"
        DataFrame(Arrow.Table(fpath_df))
    else
        if reload
            @info "Reload requested, loading afresh from MLflow …"
        else
            @info "Serialized DataFrame not found, loading afresh from MLflow …"
        end
        mlfexp = getexperiment(mlf, expname)
        mlfruns = searchruns(
            mlf,
            mlfexp;
            filter="attributes.status = \"FINISHED\" AND tags.status = \"usable\"",
            max_results,
        )
        safesave(fpath_mlfruns, (; mlfruns))
        @info "Loaded $(length(mlfruns)) runs from experiment $expname."
        @info "Wrote mlfruns objects to $fpath_mlfruns."
        df = runs2df(mlfruns)
        Arrow.write(fpath_df, df)
        @info "Wrote DataFrame to $fpath_df."
        df
    end
    return df
end

"""
Abstract version of loadorfetchusable but maybe not as robust wrt file names and
stuff (I'll keep both around for now)?
"""
function loadorfetchfilter(mlf, expname, filter; reload=false)
    # MLflow filter strings treat single and double quotes equally (and single
    # quotes are less problematic in file names).
    filter = replace(filter, "\"" => "'")
    # Be slightly more safe wrt file names (looking at you, Windows).
    for symb in ['<', '>', ':', '"', '/', '\\', '|', '?', '*']
        if contains(filter, symb)
            error(
                "loadorfetchfilter won't work with `filter`s that contain $symb",
            )
        end
    end

    @info "Loading \"$filter\" for experiment $expname  …"
    fpath = datadir(
        "20-algorithms",
        "loadorfetchusable",
        savename("mlfrunsdf", (; expname, filter), "jls"),
    )
    (; mlfruns, df) = if !reload && isfile(fpath)
        @info "Deserializing existing DataFrame from $fpath …"
        deserialize(fpath)
    else
        if reload
            @info "Reload requested, loading afresh from MLflow …"
        else
            @info "Serialized DataFrame not found, loading afresh from MLflow …"
        end
        mlfexp = getexperiment(mlf, expname)
        mlfruns = searchruns(mlf, mlfexp; filter=filter)
        @info "Loaded $(length(mlfruns)) runs from experiment $expname."
        df = runs2df(mlfruns)
        nt = (; mlfruns, df)
        safesave(fpath, nt)
        nt
    end
    return (; mlfruns, df)
end

"""
This is expensive, consider running it in isolation/in the background by doing:

```
julia> fetchhistories("655846")
```
"""
function fetchhistories(mlf, df; dname)
    jobids = get.(split.(df.run_name, "_"), 1, missing)
    if any(jobids .!= jobids[1])
        error("Different JobIDs are not supported yet by `fetchhistories`")
    end
    jobid = jobids[1]
    # TODO Try safesave instead of mkpath & serialize
    mkpath(dname)
    # TODO Load this from disk and check which ones are missing and load only
    # those
    # Each of these @showprogress loops takes ~0.5s * nrow(df) time which is a
    # lot.
    for metric in
        ["alg.diss", "alg.mae", "alg.nrules", "alg.internal.elitist_fitness"]
        runid_dgpsha = @chain df begin
            @subset $"params.algorithm" .== "SupRB"
            @select Cols("run_id", "params.dgp.sha_condset")
        end
        dfmetric = DataFrame()
        @showprogress for row in eachrow(runid_dgpsha)
            local hst = gethistory(mlf, row.run_id, metric)
            dfmetric_run = DataFrame(fill(row, nrow(hst)))
            dfmetric_run = hcat(dfmetric_run, hst)
            append!(dfmetric, dfmetric_run)
        end
        # TODO Deduplicate fname with deserialize below
        @warn "Reconsider to not serialize (this is not future proof!)"
        serialize(dname * "/$(jobid)_$metric.jls", dfmetric)
    end
end
function fetchhistories(jobid)
    urlmlf = if gethostname() == "anaxagoras"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)
    (; mlfruns, df) = loadorfetchdata(mlf, jobid; reload=true)
    return fetchhistories(mlf, df)
end

function boxes(jobid; region=0.95)
    @info "Will now compute boxes from JobID=$jobid."

    # This parse thing is so so very ugly but no time to make nicer rn.
    df = Experiments.readgencondsets(
        jobid;
        dropcensored=false,
        endings=[".csv", ".csv.part"],
    )

    @info "Sampling efficiency per K of interest of $jobid:"
    progress = @chain df begin
        @subset :K .∈ Ref([1, 2, 4, 9, 20])
        @groupby [:DX, :rate_coverage_min, :K]
        combine(_, nrow)
        @rename :count = :nrow
        @transform :successrate = :count ./ nrow(df)
        @transform :completedrate = min.(:count ./ 100, 1.0)
        @orderby :K
    end
    display(progress)

    @info "Dropping rows not achieving `rate_coverage_min` …"
    @subset! df :rate_coverage .>= :rate_coverage_min

    @info "Computing boxes …"
    c = 2.0
    colmin = 0.0
    colmax = 1.0
    dfboxes = @chain df begin
        @groupby [:DX, :rate_coverage_min, :K]
        combine(_) do sdf
            return merge(
                box(sdf, :mean_beta; c, colmin, colmax, region),
                box(sdf, :rate_var_beta; c, colmin, colmax, region),
            )
        end
    end
    # innerjoin(df, dfboxes, on=[:DX, :rate_coverage_min, :K])

    return dfboxes
end

function box(sdf, col; c, colmin, colmax, region=0.95)
    factor_padding = c / sqrt(length(sdf[:, col]))
    # col_min = minimum(sdf[:, col])
    # col_max = maximum(sdf[:, col])
    padding = (1 - region) / 2
    col_min = quantile(sdf[:, col], padding)
    col_max = quantile(sdf[:, col], 1 - padding)
    col_maxmin = col_max - col_min
    lcol = max(col_min - factor_padding .* col_maxmin, colmin)
    ucol = min(col_max + factor_padding .* col_maxmin, colmax)
    return NamedTuple((
        Symbol("l" * string(col)) => lcol,
        Symbol("u" * string(col)) => ucol,
    ))
end

function loadmaelbounds(dgpmeta)
    ls = readdir(datadir("10-dgps", "datasets"))
    cands = filter(ls) do fname
        return startswith(fname, "maelbounds") &&
               occursin("gitdgp=$(dgpmeta.git)", fname) &&
               occursin("seeddgp=$(dgpmeta.seeddgp)", fname) &&
               occursin("sha_condset=$(dgpmeta.sha_condset)", fname)
    end
    cands = datadir.("10-dgps", "datasets", cands)
    maelbounds = TOML.parsefile.(cands)
    if !all(maelbounds .== Ref(maelbounds[1]))
        @warn "available maelbounds for this DGP differ, using most " *
              "recent commit on this machine"
        gitcommits = [
            Base.match(r"__gitcommit=((?:(?!__).)+)__", cand)[1] for
            cand in cands
        ]
        dates = [commitdate(c) for c in first.(gitcommits, 20)]
        if count(isnothing, dates) > 0
            @warn "some commits are not available on this machine, ignoring them"
        end
        idx = argmax(map(dates) do d
            if isnothing(d)
                "0"
            else
                d
            end
        end)
        return maelbounds[idx]
    else
        # May return any of the dicts since they are equal.
        return maelbounds[1]
    end
end

function commitdate(commit::AbstractString)
    cmd = `git show -s --format=%ci $commit`
    return success(cmd) ? strip(readchomp(cmd)) : nothing
end

# Interactively asks for password.
getconn() = LibPQ.Connection(
    "dbname=hoffmadamlflow host=localhost user=hoffmada port=5432",
)

"""
MLflow is OK for a couple of runs but querying gets. So. Unbearably. Slow. Even
my cache-based workflow has become unbearable recently. Since I have database
access, let's fetch directly from the database.
"""
function loadruns(run_ids; conn=getconn())
    #! format: off
    # Mimick MLflow which only selects these columns from the `runs` table.
    # "artifact_uri"
    # "end_time"
    # "experiment_id"
    # "lifecycle_stage"
    # "run_id"
    # "run_name"
    # "start_time"
    # "status"
    runs = DataFrame(execute(conn, """
        SELECT
            r.artifact_uri,
            r.end_time,
            r.experiment_id,
            e.name AS experiment_name,
            r.lifecycle_stage,
            r.run_uuid AS run_id,
            r.name AS run_name,
            r.start_time,
            r.status
        FROM runs r
        JOIN experiments e ON r.experiment_id = e.experiment_id
        WHERE r.run_uuid = ANY(\$1)
    """, [run_ids]))

    params = DataFrame(execute(conn, """
        SELECT run_uuid AS run_id, key, value
        FROM params
        WHERE run_uuid = ANY(\$1)
    """, [run_ids]))
    params_wide = unstack(params, :run_id, :key, :value; renamecols=k -> "params.$k")

    metrics = DataFrame(execute(conn, """
        SELECT run_uuid AS run_id, key, value
        FROM latest_metrics
        WHERE run_uuid = ANY(\$1)
    """, [run_ids]))
    metrics_wide = unstack(metrics, :run_id, :key, :value; renamecols=k -> "metrics.$k")

    tags = DataFrame(execute(conn, """
        SELECT run_uuid AS run_id, key, value
        FROM tags
        WHERE run_uuid = ANY(\$1)
    """, [run_ids]))
    tags_wide = unstack(tags, :run_id, :key, :value; renamecols=k -> "tags.$k")
    #! format: on

    df = leftjoin(runs, params_wide; on=:run_id)
    df = leftjoin(df, metrics_wide; on=:run_id)
    df = leftjoin(df, tags_wide; on=:run_id)

    return df
end

function _loadhpo(conn=getconn())
    #! format: off
    run_ids = DataFrame(execute(conn, """
        SELECT r.run_uuid
        FROM runs r
        JOIN experiments e ON r.experiment_id = e.experiment_id
        JOIN tags t ON
            r.run_uuid = t.run_uuid AND
            t.key = 'status' AND
            t.value = 'usable'
        WHERE e.name IN ('HPO') AND
            r.lifecycle_stage = 'active';
    """))
    #! format: on

    return loadruns(run_ids.run_uuid; conn)
end

"""
Define a fixed order of HPO DGPs.
"""
function hpo_dgps()
    (; dgps, git_dgps) = getdgps()

    dgps = sort(dgps, [order(:rate_coverage_min; rev=true), :DX, :K])

    dgps[!, :ndatasets] .= 1
    dgps[!, :nreps] .= 3

    return (; dgps, git_dgps)
end

function hpo_dgp(idx_dgp)
    (; dgps, git_dgps) = hpo_dgps()
    row = dgps[idx_dgp, :]
    return loaddgp(row, git_dgps)
end

const m_hpo = convert(Int, log2(64))

# Seed for the scrambled Sobol' sequence–based config set. Got this from
# rand(Int).
const seedconfigs = 4309683285142664733

function loadhpo(; reload=false)
    dir_df = datadir("20-algorithms", "loadhpo")
    mkpath(dir_df)
    fpath_df = dir_df * "/" * savename("df", (;), "arrow")

    df = if !reload && isfile(fpath_df)
        @info "Deserializing existing DataFrame from $fpath_df …"
        DataFrame(Arrow.Table(fpath_df))
    else
        if reload
            @info "Reload requested, loading afresh from MLflow DB …"
        else
            @info "Serialized DataFrame not found, loading afresh from " *
                  "MLflow DB …"
        end

        df = _loadhpo()

        @info "Loaded $(nrow(df)) HPO runs."
        Arrow.write(fpath_df, df)
        @info "Wrote DataFrame to $fpath_df."
        df
    end

    # Un-Arrow.
    @info "Loading into RAM …"
    df = copy(df)

    @info "Parsing numeric columns …"
    mapcols!(MLFlowUtils.parseth, df)

    @info "Parsing date columns …"
    df[!, "start_time"] .= _todatetime.(df.start_time)
    df[!, "end_time"] .= passmissing(_todatetime).(df.end_time)

    @info "Adding helpful additional columns …"
    df[!, "duration"] = df.end_time .- df.start_time
    df[!, "duration_min"] =
        Missings.replace(df.end_time, now()) .- df.start_time

    # Discard prestudy runs that considered several data sets.
    @rsubset! df $"params.run.seedtrain" == 100

    # Discard K=20 stuff. There is none.
    # @rsubset! df $"params.dgp.K" <= 9
    @assert all(df.var"params.dgp.K" .<= 9)

    # Just in case.
    dfdgps, git_dgps = hpo_dgps()
    @assert nrow(df) == nrow(
        innerjoin(
            df,
            dfdgps;
            on=[
                "params.dgp.seeddgp" => "seeddgp",
                "params.dgp.sha_condset" => "sha",
            ],
        ),
    )

    # Only keep variants that I'm interested in.
    dfvariants = DataFrame(CSV.File("scripts/thesis/20-algorithms/HPO.csv"))
    df = innerjoin(
        df,
        dfvariants;
        on=["params.algorithm" => "algorithm", "params.variant" => "variant"],
    )

    return df
end

function _todatetime(mlflowtime)
    return Dates.unix2datetime(round(mlflowtime / 1000)) +
           Millisecond(mlflowtime % 1000) +
           # TODO Consider to use TimeZones.jl
           # Add my timezone.
           Hour(2)
end

function _loadfinals(conn=Experiments.getconn())
    #! format: off
    run_ids = DataFrame(execute(conn, """
        SELECT r.run_uuid
        FROM runs r
        JOIN experiments e ON r.experiment_id = e.experiment_id
        JOIN tags t ON
            r.run_uuid = t.run_uuid AND
            t.key = 'status' AND
            t.value = 'usable'
        WHERE e.name IN ('finals') AND
            r.lifecycle_stage = 'active';
    """))
    #! format: on

    return loadruns(run_ids.run_uuid; conn)
end

function loadfinals(; reload=false)
    dir_df = datadir("20-algorithms", "loadfinals")
    mkpath(dir_df)
    fpath_df = dir_df * "/" * savename("df", (;), "arrow")

    df = if !reload && isfile(fpath_df)
        @info "Deserializing existing DataFrame from $fpath_df …"
        DataFrame(Arrow.Table(fpath_df))
    else
        if reload
            @info "Reload requested, loading afresh from MLflow DB …"
        else
            @info "Serialized DataFrame not found, loading afresh from " *
                  "MLflow DB …"
        end

        df = _loadfinals()

        @info "Loaded $(nrow(df)) finals runs."
        Arrow.write(fpath_df, df)
        @info "Wrote DataFrame to $fpath_df."
        df
    end

    # Un-Arrow.
    @info "Loading into RAM …"
    df = copy(df)

    @info "Parsing numeric columns …"
    mapcols!(MLFlowUtils.parseth, df)

    @info "Parsing date columns …"
    df[!, "start_time"] .= Experiments._todatetime.(df.start_time)
    df[!, "end_time"] .= passmissing(Experiments._todatetime).(df.end_time)

    @info "Adding helpful additional columns …"
    df[!, "duration"] = df.end_time .- df.start_time
    df[!, "duration_min"] =
        Missings.replace(df.end_time, now()) .- df.start_time

    # Just in case.
    dfdgps, git_dgps = hpo_dgps()
    @assert nrow(df) == nrow(
        innerjoin(
            df,
            dfdgps;
            on=[
                "params.dgp.seeddgp" => "seeddgp",
                "params.dgp.sha_condset" => "sha",
            ],
        ),
    )

    # Just in case.
    dfvariants = DataFrame(CSV.File("scripts/thesis/20-algorithms/finals.csv"))
    @assert nrow(df) == nrow(
        innerjoin(
            df,
            dfvariants;
            on=[
                "params.algorithm" => "algorithm",
                "params.variant" => "variant",
            ],
        ),
    )

    # Join MAEs of the (three) test sets. Since they have the same size, the
    # results equals a test set of 3× the size.
    @rtransform! df $"metrics.test.abserr.y.mean.mean" =
        mean(values(AsTable(Cols(r"^metrics\.test\.abserr\.y\.mean\..*$"))))

    @rtransform! df $"metrics.test.abserr.y_pred_dgp.mean.mean" = mean(
        values(
            AsTable(Cols(r"^metrics\.test\.abserr\.y_pred_dgp\.mean\..*$")),
        ),
    )

    # Next, add DGP and algvar indices so that the Turing model can properly
    # index into Arrays of parameters.
    #
    # Get DGPs in the canonical order and add those indices to the data.
    dfdgps, _ = hpo_dgps()
    @chain dfdgps begin
        @transform! $"params.idx_dgp" = 1:(nrow(dfdgps))
        @select! Cols(:sha, :seeddgp, "params.idx_dgp")
    end
    # Add index column by joining.
    df = innerjoin(
        df,
        dfdgps;
        on=[
            "params.dgp.sha_condset" => "sha",
            "params.dgp.seeddgp" => "seeddgp",
        ],
    )

    # Define a canonical algvar order.
    @rtransform! df $"params.algvar" =
        $"params.algorithm" * " " * string($"params.variant")
    algvars = @chain df begin
        getproperty("params.algvar")
        unique
        sort
    end
    algvars_inv = Dict(algvars .=> 1:length(algvars))
    @rtransform! df $"params.idx_algvar" = algvars_inv[$"params.algvar"]

    # Center and scale stuff that we'll regress on later.
    @chain df begin
        @transform! $"params.dgp.DX_std" =
            ($"params.dgp.DX" .- mean($"params.dgp.DX")) ./
            std($"params.dgp.DX")
        @transform! $"params.dgp.K_std" =
            ($"params.dgp.K" .- mean($"params.dgp.K")) ./ std($"params.dgp.K")
        # Not quite std but nevermind.
        @transform! $"params.dgp.rcm_std" =
            $"params.dgp.rate_coverage_min" .-
            mean($"params.dgp.rate_coverage_min")
    end

    return df
end

end # module
