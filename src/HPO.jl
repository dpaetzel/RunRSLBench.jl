module HPO

using Memoize
using StatsBase

using ..Experiments

export addhpoobj!, adddom!, addranks!, objbox

struct ObjBox{T<:Real}
    lmae::T
    umae::T
    lKp1::Int
    uKp1::Int

    function ObjBox{T}(lmae, umae, lKp1, uKp1) where {T<:Real}
        if lmae >= umae || lKp1 >= uKp1
            error("box is empty or singleton")
        else
            new(lmae, umae, lKp1, uKp1)
        end
    end
end

function ObjBox(; lmae::T, umae::T, lKp1, uKp1) where {T<:Real}
    return ObjBox{T}(lmae, umae, lKp1, uKp1)
end

"""
Compute lower and upper bounds for the objective values to be able to min-max
scale them.

Since evaluation within this prestudy treats the other training sets as
holdouts, evaluates MAE on each of them and then averages over those MAEs, the
same is done for the ideal and nadir MAEs as well.
"""
function objbox(dgpmeta, seedtrain)
    datas = loadtrainingdata(dgpmeta)
    otherseeds = filter(!=(seedtrain), keys(datas))

    # MAE upper bound.
    #
    # Fit primitive models on the training set.
    y = datas[seedtrain].y
    models = [f(y) for f in [minimum, maximum, mean, median]]
    # Evaluate primitive models on the other training sets, compute the mean
    # over those training sets and keep the worst mean MAE seen.
    mean_mae_worst = -Inf
    for model in models
        mean_mae =
            mean([mean(abs.(datas[seed].y .- model)) for seed in otherseeds])
        if mean_mae > mean_mae_worst
            mean_mae_worst = mean_mae
        end
    end
    umae = mean_mae_worst

    # MAE lower bound.
    #
    # Load results of the MC simulation.
    lbounds = loadmaelbounds(dgpmeta)
    # Compute mean over the other (holdout) training sets as the ideal MAE.
    mean_mae_lbound =
        mean([lbounds["trainingdata"][string(seed)] for seed in otherseeds])
    lmae = mean_mae_lbound

    # (K+1) upper bound.
    uKp1 = min(length(y), 1024)

    # (K+1) lower bound.
    lKp1 = 1

    return ObjBox(; lmae, umae, lKp1, uKp1)
end

function minmaxscale(box::ObjBox{T}, mae::T, Kp1) where {T<:Real}
    maescaled = (mae - box.lmae) / (box.umae - box.lmae)

    Kp1scaled = (Kp1 - box.lKp1) / (box.uKp1 - box.lKp1)

    return (; mae=maescaled, Kp1=Kp1scaled)
end

function objeuclid(mae::T, Kp1, mae_ideal::T, Kp1_ideal) where {T<:Real}
    return sqrt((mae_ideal - mae)^2 + (Kp1_ideal - Kp1)^2)
end

function ideals(dgpmeta, seedtrain)
    datas = loadtrainingdata(dgpmeta)
    otherseeds = filter(!=(seedtrain), keys(datas))

    mae_ideal = mean([
        mean(abs.(datas[seed].y .- datas[seed].y_pred_dgp)) for
        seed in otherseeds
    ])
    Kp1_ideal = dgpmeta.K + 1

    return mae_ideal, Kp1_ideal
end

"""
Minimum of this objective is 0 (because Euclidean distance).
"""
@memoize function objective(dgpmeta, seedtrain)
    box = objbox(dgpmeta, seedtrain)
    mae_ideal, Kp1_ideal = ideals(dgpmeta, seedtrain)

    mae_ideal_scaled, Kp1_ideal_scaled =
        HPO.minmaxscale(box, mae_ideal, Kp1_ideal)

    obj_max = HPO.objeuclid(1.0, 1, mae_ideal_scaled, Kp1_ideal_scaled)

    function _objective(
        mae::T,
        Kp1;
        colholdout_scaled,
        colnrules_scaled,
    ) where {T<:Real}
        mae_scaled, Kp1_scaled = HPO.minmaxscale(box, mae, Kp1)

        obj = HPO.objeuclid(
            mae_scaled,
            Kp1_scaled,
            mae_ideal_scaled,
            Kp1_ideal_scaled,
        )

        return Dict(
            "hpo.objective" => obj,
            colholdout_scaled => mae_scaled,
            colnrules_scaled => Kp1_scaled,
        )
    end
    return Dict(
        "hpo.fobj" => _objective,
        "hpo.obj_max" => obj_max,
        "params.dgp.mae_ideal" => mae_ideal,
        "params.dgp.Kp1_ideal" => Kp1_ideal,
        "params.dgp.mae_ideal.scaled" => mae_ideal_scaled,
        "params.dgp.Kp1_ideal.scaled" => Kp1_ideal_scaled,
    )
end

function addhpoobj!(df; summarize_reps=nothing)
    # Just for dev'ing, keep the original DF around.
    df_ = df

    # Summarize across repetitions if that's requested.
    funcname_summarize_reps = string(summarize_reps)
    if !isnothing(summarize_reps)
        meanornot = "_mean"

        df = @chain df begin
            # Can always join df and df_ if I need more columns from the
            # original df.
            @groupby Cols(
                groupby_dgp,
                groupby_algvar,
                "params.run.seedtrain",
                # This trusts that `idxconfig` differs if `params.alg.*`
                # differs but I think this can be assumed.
                r"params.idxconfig",
            )
            combine(
                _,
                names(_, Union{Real,Missing}) .=>
                    summarize_reps .=>
                    # In case I don't always use mean, get the name of the
                    # function. I have not tested this well and will probably
                    # use mean most of the time anyways.
                        (n -> "$(n)_$funcname_summarize_reps"),
            )
        end
    else
        meanornot = ""
    end

    # Add a column for the mean over the holdouts and check whether that mean is
    # always over 2 values (1 train, 2 holdouts in the prestudy).
    #
    # Check whether the metrics.absolute_error.mean.* field for the seed used in
    # training is missing as expected.
    for row in eachrow(df)
        seedtrain = row.var"params.run.seedtrain"
        @assert ismissing(
            row["metrics.absolute_error.mean.$seedtrain$meanornot"],
        )
    end
    # Since the metrics.absolute_error.mean.* is missing (previous check), we
    # can simply (ab-)use skipmissing to get the sum over the holdout datasets.
    #
    # This mean is computed left-to-right (ergo no grouping necessary).
    colholdout = "metrics.absolute_error.mean$meanornot.holdout_mean"
    @rtransform! df $colholdout = mean(
        skipmissing((values(
            AsTable(Cols(r"^metrics\.absolute_error\.mean\..*$")),
        ))),
    )

    colholdout = "metrics.absolute_error.mean$meanornot.holdout_mean"
    colnrules = "metrics.nrules_incldefault$meanornot"
    colholdout_scaled = "$colholdout.scaled"
    colnrules_scaled = "$colnrules.scaled"
    # Add HPO objectives.
    df = @chain df begin
        @groupby Cols(r"^params\.dgp\..*", "params.run.seedtrain")
        combine(_) do sdf
            seedtrain = only(unique(sdf.var"params.run.seedtrain"))
            return _addhpoobj!(sdf; seedtrain, colholdout, colnrules)
        end

        # Not sure where the missing in the type comes from (probably from doing
        # stuff with SubDataFrames).
        @transform! begin
            $"objective" = disallowmissing($"objective")
            $colholdout_scaled = disallowmissing($colholdout_scaled)
            $colnrules_scaled = disallowmissing($colnrules_scaled)
        end
    end
end

groupby_algvar = ["params.algorithm", "params.variant"]

groupby_dgp = [
    # Keep these.
    "params.dgp.DX",
    "params.dgp.K",
    "params.dgp.rate_coverage_min",
    "params.study.ndatasets",
    "params.study.nreps",
    # Group by these.
    "params.dgp.sha_condset",
    "params.dgp.seeddgp",
    "params.dgp.git",
]

"""
This processes each row in isolation (i.e. keeps repetitions as they are, does
not summarize them using mean or similar).
"""
function _addhpoobj!(sdf; seedtrain, colholdout, colnrules)
    dgpmeta = @chain sdf begin
        @select Cols(r"^params\.dgp\..*")
        rename(_) do x
            return x[12:end]
        end
        # Check whether the DataFrame really only contains data about a single
        # DGP (and whether it's thus really OK to only take the first row).
        @aside @assert all(length.(unique.(eachcol(_))) .== 1)
        first
    end

    _fobj, obj_max, mae_ideal, Kp1_ideal, mae_ideal_scaled, Kp1_ideal_scaled =
        HPO.objective(dgpmeta, seedtrain)

    # Rename the fields returned by _fobj to follow the convention.
    function fobj(mae, Kp1)
        (obj, mae_scaled, Kp1_scaled) = _fobj(mae, Kp1)
        return NamedTuple([
            Symbol(objective) => obj,
            Symbol(colholdout * ".scaled") => mae_scaled,
            Symbol(colnrules * ".scaled") => Kp1_scaled,
            Symbol("params.dgp.mae_ideal") => mae_ideal,
            Symbol("params.dgp.Kp1_ideal") => Kp1_ideal,
            Symbol("params.dgp.mae_ideal.scaled") => mae_ideal_scaled,
            Symbol("params.dgp.Kp1_ideal.scaled") => Kp1_ideal_scaled,
        ])
    end

    # May be helpful to have this available (e.g. for plotting).
    @rtransform! sdf :objective_max = obj_max
    @transform! sdf $AsTable = DataFrame(fobj.($colholdout, $colnrules))

    return sdf
end

# `maxconfigs` is used for some shape checking, use the maximum number of
# configs you expect per HPO run.
function adddom!(df, objs; maxconfigs=32)
    @chain df begin
        @groupby Cols(
            groupby_dgp,
            groupby_algvar,
            "params.run.seedtrain",
            # We can always group by rep without issue (if reps are still kept
            # at this point then I want to do stuff for each rep independently
            # and if reps are collapsed then this does not matter either
            # (because idx_rep is then collapsed as well)).
            "params.run.idx_rep",
        )
        # Let's keep things Checky in particular in the nreps/ntrainseeds
        # jungle. There should not be more than `maxconfig` configs per group
        # (fewer if some runs haven't finished yet).
        @aside @assert all(combine(_, nrow).nrow .<= maxconfigs)
        @transform! $"metrics.isdominated" =
            dominated(collect(zip(AsTable(objs)...)))
    end
end

function dominates(va, vb; mode=:minimize)
    length(va) == length(vb) ||
        throw(ArgumentError("Vectors must have the same length"))

    at_least_one_better = false
    if mode == :minimize
        for (a, b) in zip(va, vb)
            if a > b
                return false
            end
            at_least_one_better |= (a < b)
        end
    elseif mode == :maximize
        for (a, b) in zip(va, vb)
            if a < b
                return false
            end
            at_least_one_better |= (a > b)
        end
    else
        throw(ArgumentError("Unsupported mode $mode"))
    end
    return at_least_one_better
end

"""
Return a BitVector marking dominated items. I.e. `vs[.!dominated(vs)]` are the
nondominated items in `vs`.
"""
function dominated(vs; mode=:minimize)
    n = length(vs)
    domd = falses(n)
    for i in 1:n
        if domd[i]
            continue
        end

        for j in 1:n
            if dominates(vs[j], vs[i]; mode)
                domd[i] = true
                break
            end
        end
    end
    return domd
end

function addranks!(df; maxconfigs=32)
    @assert "objective" ∈ names(df)
    @assert "metrics.isdominated" ∈ names(df)

    @chain df begin
        @groupby Cols(
            groupby_dgp,
            groupby_algvar,
            "params.run.seedtrain",
            # We can always group by rep without issue (if reps are still kept
            # at this point then I want to do stuff for each rep independently
            # and if reps are collapsed then this does not matter either
            # (because idx_rep is then collapsed as well)).
            "params.run.idx_rep",
        )
        # Let's keep things Checky in particular in the nreps/ntrainseeds
        # jungle. There should not be more than `maxconfig` configs per group
        # (fewer if some runs haven't finished yet).
        @aside @assert all(combine(_, nrow).nrow .<= maxconfigs)
        @transform! $"rank" = ordinalrank(
            # collect(zip(AsTable([$"metrics.isdominated", $"objective"])...)),
            collect(zip(AsTable(["metrics.isdominated", "objective"])...)),
        )
        # combine(_) do sdf
        #     sdf[!, "rank"] = ordinalrank(
        #         eachrow(sdf[:, ["metrics.isdominated", "objective"]]),
        #     )
        #     Main.@infiltrate
        #     return error("Infiltrated")
        # end
    end
end

end # module
