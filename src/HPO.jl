module HPO

using StatsBase

using ..Experiments

export objbox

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
    uKp1 = min(length(y), 8192)

    # (K+1) lower bound.
    lKp1 = 1

    return ObjBox(; lmae, umae, lKp1, uKp1)
end

function minmaxscale(box::ObjBox{T}, mae::T, Kp1) where {T<:Real}
    maescaled = (mae - box.lmae) / (box.umae - box.lmae)

    Kp1scaled = (log(Kp1) - log(box.lKp1)) / (log(box.uKp1) - log(box.lKp1))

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
function objective(dgpmeta, seedtrain)
    box = objbox(dgpmeta, seedtrain)
    mae_ideal, Kp1_ideal = ideals(dgpmeta, seedtrain)

    mae_ideal_scaled, Kp1_ideal_scaled =
        HPO.minmaxscale(box, mae_ideal, Kp1_ideal)

    obj_max = HPO.objeuclid(1.0, 1, mae_ideal_scaled, Kp1_ideal_scaled)

    function _objective(mae::T, Kp1) where {T<:Real}
        mae_scaled, Kp1_scaled = HPO.minmaxscale(box, mae, Kp1)

        obj = HPO.objeuclid(
            mae_scaled,
            Kp1_scaled,
            mae_ideal_scaled,
            Kp1_ideal_scaled,
        )

        return (obj, mae_scaled, Kp1_scaled)
    end
    return _objective, obj_max
end

end # module
