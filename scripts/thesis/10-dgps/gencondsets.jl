using Accessors
using Comonicon
using DataFrames
using DataFramesMeta
using Dates
using Distributed
using Distributions
using DrWatson
using LandscapeSimple
using ProgressMeter
using Random
using Serialization
using SHA

using RSLModels.Intervals
using RSLModels.Utils
using RunRSLBench.Experiments

include("_gencondsetscriterion.jl")

"""
# Args

- `DXs`: Input space dimensions to sample for.
- `rate_coverage_min`: Minimum input space coverage rate to sample for.

# Options

- `--n-iter-max`: Maximum number of times to sample (i.e. stop after generating
  this many samples even if the termination condition is not fulfilled yet).
- `--usemmap`: Whether to memory-map large arrays (X, y, matching matrices, …)
  to disk and save RAM that way.
- `--seed`: Random seed to use for scrambling the Sobol' sequence.
- `--jobid`: For storing artifacts in the right location.
- `--fixed-abs`: Whether to use fixed alpha_s, beta_s, s_min parameters.
- `--boxfrom`: If given, which JobID to use to compute boxes for restricting
  beta hyperparameter priors.
"""
@main function mysample(
    DX::Int,
    rate_coverage_min::Float64;
    n_iter_max::Int=2^20,
    usemmap::Bool=false,
    seed::Int=31,
    jobid::String="",
    fixed_abs::Bool=false,
    boxfrom::String="",
)
    # If beta hyperparameter priors are to be boxed, compute that right away.
    if !isempty(boxfrom)
        # We compute all the boxes here every time, I don't think this matters
        # but it's of course ugly.
        dfboxes = Experiments.boxes(boxfrom)

        # Restrict to the boxes that this process cares about.
        @subset! dfboxes :DX .== DX .&&
                         :rate_coverage_min .== rate_coverage_min .&&
                         :K .∈ Ref([1, 2, 4, 9, 20])
        # TODO Un-hardcode Ks here
    end

    # Note that this is of course not the nicest DrWatson way but I don't want
    # to rewrite everything right now. We thus only generate the path via
    # DrWatson and keep the rest as is.
    dpath = path_gencondsets(jobid)
    mkpath(dpath)
    mkpath("$dpath/condsets")
    fpath_meta = "$dpath/meta.toml"
    if isfile(fpath_meta)
        m3ta = TOML.parsefile(fpath_meta)
        @assert m3ta["gitcommit"] == gitdescribe()
        @assert m3ta["jobid"] == jobid
        @assert m3ta["seed"] == seed
    else
        m3ta = Dict(
            "date" => now(),
            "jobid" => jobid,
            "seed" => seed,
            "gitcommit" => gitdescribe(),
        )
        open(fpath_meta, "w") do f
            return TOML.print(f, m3ta)
        end
    end

    seeds = rand(Random.Xoshiro(seed), 0:typemax(Int), n_iter_max)

    @everywhere include((@__DIR__) * "/_gencondsets.jl")

    # Prepare the file name for the summary file. Include a short random ID to
    # keep the file name readable while decreasing the possibility of collisions
    # in the filename (Julia 1.9.3 does not support a `prefix` parameter for
    # `mktemp` but only for `mktempdir` and I want a .csv file during running
    # already)
    idrand = join(rand(vec(['a':'z'; 'A':'Z'; '0':'9']), 4))
    dtime = Dates.format(now(), "yyyy-mm-dd-HH-MM-SS-sss")
    fname = "$dtime-$idrand-dgps-DX$DX-rcm$(rate_coverage_min)-seed$seed.csv"

    # Pattern from
    # https://github.com/timholy/ProgressMeter.jl/tree/master#tips-for-parallel-programming
    # (but fixed).
    prog = Progress(n_iter_max)
    channel = RemoteChannel(() -> Channel{Bool}())
    channel_out = RemoteChannel(() -> Channel{Any}())
    # Note that we make this channel buffered such that we can put a value there
    # and every worker only queries that value (without removing it).
    channel_done = RemoteChannel(() -> Channel{Bool}(1))
    # Same with this, the only process that cleans this is the aggregator that
    # keeps it updated.
    channel_enoughs = RemoteChannel(() -> Channel{Dict{Int,Bool}}(1))

    # Open partial summary file in append mode.
    fpath = dpath * "/" * fname
    fpath_part = fpath * ".part"
    fhandle = open(fpath_part, "a")
    @info "Opened $fpath_part for writing …"

    # Generate an empty `DataFrame` that mirrors the current state of the
    # summary file.
    df = DataFrame(;
        DX=Int[],
        rate_coverage_min=Float64[],
        sha=String[],
        rate_coverage=Float64[],
        K=Int[],
        volume_mean=Float64[],
        volume_var=Float64[],
        rate_overlap=Float64[],
        mean_beta=Float64[],
        rate_var_beta=Float64[],
        spread_min=Float64[],
        a=Float64[],
        b=Float64[],
    )

    @sync begin
        # The first task updates the progress bar and collects the results.
        @async while take!(channel)
            out = take!(channel_out)

            # TODO If schema file does not exist, create it

            (path, io) = mktemp()
            @warn "Reconsider to not serialize (this is not future proof!)"
            serialize(io, out[:intervals])
            # Gotta seek to start of file so that we can compute the SHA.
            seek(io, 0)
            sha = bytes2hex(SHA.sha256(io))
            close(io)
            # Sometimes, an already-existing condition set may be sampled again
            # (resulting in the same SHAs). In that case, remove the
            # just-created `.jls` file.
            if !isfile("$dpath/condsets/$sha.jls")
                mv(path, "$dpath/condsets/$sha.jls")
            else
                rm(path)
            end

            # Accessors are the best.
            row = @insert (@delete out.intervals).sha = sha

            # Push to in-memory summary `DataFrame`.
            push!(df, row)

            # Push to on-disk summary file.
            line = join(row, ",")
            println(fhandle, line)

            (enoughs, counts) = sampledenough(df; n_iter_max=n_iter_max)

            if all(values(enoughs))
                # If we did not yet signal done, signal it. We can check whether
                # we signalled already by invoking `isready` which checks
                # whether the channel contains a value.
                if !isready(channel_done)
                    put!(channel_done, true)
                end
            end

            # Update counts by taking the previous value out of the channel (if
            # there is one) and setting the new value.
            if isready(channel_enoughs)
                take!(channel_enoughs)
            end
            put!(channel_enoughs, enoughs)

            # Flush the file every 100th time or so.
            if rand() < 0.01
                flush(fhandle)
            end
            next!(
                prog;
                showvalues=[
                    ("Signalled stop", isready(channel_done)),
                    ("Last message", counts),
                ],
            )
        end

        # The second task does the computation.
        @async begin
            # Note that we have to add a `@sync` here since otherwise the
            # `false` is written to the channel first.
            @sync @distributed for seed_local in seeds
                # Note that this is somewhat suboptimal because we always loop
                # `n_iter_max` times even if we're done after a few iterations
                # (in that case, the loop only contains this check).
                if isready(channel_done)
                    break
                end

                if isready(channel_enoughs)
                    useenoughs = true
                    enoughs = fetch(channel_enoughs)
                else
                    useenoughs = false
                end

                rng = Random.Xoshiro(seed_local)

                # Default values to use.
                mean_beta_min = 0.01
                mean_beta_max = 0.99
                rate_var_beta_min = 0.0
                rate_var_beta_max = 1.0

                # If we should sample from boxes defined by a pilot, overwrite
                # the default values.
                if !isempty(boxfrom)
                    # The check whether there are values of false prevents edge
                    # cases where `dfboxes` is empty which results in `sample`
                    # failing.
                    let dfboxes = if useenoughs && !all(values(enoughs))
                            # Only consider boxes that we did not yet sample enough from.
                            @subset dfboxes .!get.(Ref(enoughs), :K, false)
                        else
                            # If we don't have info on what box was sampled
                            # enough, sample from either of them.
                            dfboxes
                        end
                        # Draw one of the boxes.
                        (;
                            lmean_beta,
                            umean_beta,
                            lrate_var_beta,
                            urate_var_beta,
                        ) = sample(rng, eachrow(dfboxes))
                        mean_beta_min = lmean_beta
                        mean_beta_max = umean_beta
                        rate_var_beta_min = lrate_var_beta
                        rate_var_beta_max = urate_var_beta
                    end
                end

                out = mysample1(
                    rng,
                    DX,
                    rate_coverage_min;
                    usemmap=usemmap,
                    n_intervals_max=30,
                    fixed_alpha_beta_smin=fixed_abs,
                    mean_beta_min,
                    mean_beta_max,
                    rate_var_beta_min,
                    rate_var_beta_max,
                )

                # Trigger process bar update and result fetching.
                put!(channel, true)

                # Push result.
                put!(channel_out, out)
            end
            # Tell the progress bar and result fetching task to finish.
            put!(channel, false)
        end
    end

    close(fhandle)
    try
        mv(fpath_part, fpath)
        @info "Successfully moved $fpath_part to $fpath."
    catch e
        if isa(e, ArgumentError)
            @error e
            @info "Consider to simply rename the .part file to a not-yet-used name."
        else
            rethrow(e)
        end
    end

    return nothing
end
