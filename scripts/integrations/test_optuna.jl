const PYOptuna = PyNULL()

function __init__()
    copy!(PYOptuna, pyimport("optuna")["DecisionTreeRegressor"])
    return nothing
end
