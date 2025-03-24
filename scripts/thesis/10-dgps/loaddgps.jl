using DrWatson
using MLJ
using RSLModels.Models
using Random
using Serialization

using RunRSLBench.Experiments

function fpath_datasets(dgp, dgpmeta; git=nothing)
    addgit(dict) =
        if isnothing(git)
            tag!(dict)
        else
            dict[:gitcommit] = git
            dict
        end

    return datadir(
        "10-dgps",
        "datasets",
        savename(
            "datasets",
            addgit(
                Dict(
                    pairs((;
                        dgpmeta.seeddgp,
                        gitdgp=dgpmeta.git,
                        dgpmeta.sha_condset,
                    )),
                ),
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
    maes_dgp = Dict()
    rmses_dgp = Dict()
    for (seedtest, (X_test, y_test, _)) in datas_test
        y_test_pred_dgp = output_mean(dgp, X_test)
        # Have to apply the standardization transformation to unstandardized DGP
        # outputs.
        y_test_pred_dgp_stdz = MLJ.transform(mach_stdz, y_test_pred_dgp)
        maes_dgp[seedtest] = mae(y_test_pred_dgp_stdz, y_test)
        rmses_dgp[seedtest] = rmse(y_test_pred_dgp_stdz, y_test)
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
    return (;
        datas,
        datas_test,
        maes_dgp,
        rmses_dgp,
        mach_stdz=serializable(mach_stdz),
    )
end

function loaddatasets(dgp, dgpmeta)
    # This was the commit at which the datasets where created.
    git = "d2fa771cfd836b36f63bd6d6733f9c352ffae200"

    fpath = fpath_datasets(dgp, dgpmeta; git)
    @info "⏳ Loading datasets from disk (created at Git commit " *
          "$(first(git, 8))), file size is " *
          "$(round(Int, stat(fpath).size / 1024 / 1024)) MB …"
    out = deserialize(fpath)
    @info "✅ Loaded dataset from disk."
    return out
end
