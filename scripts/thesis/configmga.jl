hpsfixed(::Type{MGARegressor}, N; testonly=false) = (;
    n_iter=128,
    size_pop=32,
    # TODO Consider to vary this
    fiteval=:NegAIC,
    x_min=0.0f0,
    x_max=1.0f0,
    nmatch_min=2,
    n_iter_earlystop=50,
    init=:rejection,
    # TODO Add rejection probability factor parameter after adding that to
    # :rejection
    # TODO init_length_max::Int after adding that to :rejection
    # Result from GECCO 2024 paper: Recombination :off trades lower rule count
    # for higher MSE while keeping MAE approximately the same. I.e. increases
    # outliers, probably due to fewer parameters.
    # Setting this to :off means that we don't have to configure a recombination
    # rate.
    recomb_rate=0.0f0,
    # TODO Run variants both with and without length niching
    select=:lengthniching,
)

function hpsvary(::Type{MGARegressor}, hps_fixed, N)
    return (;
        info=(;),
        hps_vary=(;
            init_rate_coverage_min=mkscale_discrete([0.3f0, 0.5f0, 0.8f0]),
            # mutate_p_add=TODO,
            # mutate_p_rm=TODO,
            # mutate_rate_mut=TODO,
            # mutate_rate_std=TODO,
            # TODO :select_width_window => 7,
            # TODO :select_lambda_window => 0.004f0,
            # TODO :select_size_tournament => 4,
        ),
    )
end

convergencescore(::MGARegressor, fitresult, report; rate::Real=0.2) =
    convergencescore(report.log_fitness_best; rate=rate)
