using RunRSLBench.Experiments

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
    dgp = row_dgp.dgp

    # Brace yourself for some ugly code.
    dgpmeta = Dict(pairs(row_dgp))
    delete!(dgpmeta, :dgp)
    dgpmeta[:sha_condset] = dgpmeta[:sha]
    delete!(dgpmeta, :sha)
    dgpmeta[:git] = git_dgps
    dgpmeta = NamedTuple(dgpmeta)

    @info "Using DGPs from selection at Git commit $git_dgps."
    @info "DGP with index $idx_dgp corresponds to condset with SHA $(dgpmeta.sha_condset)."
    return (; dgp, dgpmeta)
end
