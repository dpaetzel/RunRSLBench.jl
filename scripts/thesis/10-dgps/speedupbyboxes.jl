using Dates
using TOML

# Parses elapsed times like "00:02:41" or "1-21:34:26" into minutes
function parse_elapsed(s::AbstractString)
    parts = split(s, "-")
    if length(parts) == 2
        days = parse(Int, parts[1])
        time = parts[2]
    else
        days = 0
        time = parts[1]
    end
    h, m, s = parse.(Int, split(time, ":"))
    return days * 24 * 60 + h * 60 + m + s / 60
end

# Extract top-level job durations from raw Slurm output string
function extract_job_durations(raw::AbstractString)
    durations = Dict{Int,Float64}()
    for line in split(raw, '\n')
        if occursin(r"^\d+_\d\s", line)
            jobid, state, elapsed = split(strip(line))
            jobidx = parse(Int, split(jobid, "_")[end])
            durations[jobidx] = parse_elapsed(elapsed)
        end
    end
    return durations
end

function retrieve_sacct_output(jobid::String)::String
    config = TOML.parsefile("ssh.toml")
    user = config["user"]
    hostname = config["hostname"]
    cmd = `ssh $user@$hostname sacct -j $jobid -o JobID,State,Elapsed --noheader`
    try
        return String(read(cmd))
    catch e
        @error "Failed to retrieve sacct output for job $jobid" exception = e
        return ""
    end
end

# I wrap this into a doit() function so that I can `includet()` this file without it running already.
function doit()
    @warn "If you run this any later than 2025-06-14 09:26, you have to " *
          "update constants (see comment)."
    @warn "Remember to UPDATE the % done times if you use different JobIDs!"

    old_jobid = "729432"
    new_jobid = "729647"

    raw_old_jobs = retrieve_sacct_output(old_jobid)
    raw_new_jobs = retrieve_sacct_output(new_jobid)

    old_durs = extract_job_durations(raw_old_jobs)
    new_durs = extract_job_durations(raw_new_jobs)

    # Estimate old job 6 full runtime (22% done, 22 of 100 of size 20)
    estimated_old6 = haskey(old_durs, 6) ? old_durs[6] / 0.22 : 0.0
    # Estimate old job 7 full runtime (21% done, 21 of 100 of size 20)
    estimated_old7 = haskey(old_durs, 7) ? old_durs[7] / 0.21 : 0.0

    # Total durations including extrapolated jobs
    full_old =
        sum(v for (k, v) in old_durs if k < 6) +
        estimated_old6 +
        estimated_old7
    full_new = sum(v for (k, v) in new_durs)

    println("Pilot Job Timings:")
    println(raw_old_jobs)
    println("================")
    println("Σ $full_old min ≈ $(full_old / 60 / 24) d")
    println("Final Job Timings:")
    println(raw_new_jobs)
    println("================")
    println("Σ $full_new ≈ $(full_new / 60 / 24) d")

    full_speedup = full_old / full_new

    return println(
        "Estimated speedup (including extrapolated jobs 6 & 7): ",
        round(full_speedup; digits=2),
        "×",
    )
end
