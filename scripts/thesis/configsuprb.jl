using RunRSLBench.SupRB: SupRBRegressor
SupRB = SupRBRegressor

hpsfixed(::Type{SupRB}, N; testonly=false) = (;
    n_iter=testonly ? 2 : 32,
    n_initial_rules=0,
    n_rules=4,
    verbose=0,
    # Disable early stopping.
    early_stopping_patience=-1,
    # early_stopping_delta=todo,
    # Maybe tune this as well but as long as it's high enough we're probably
    # fine, see https://github.com/heidmic/suprb/issues/167 .
    rule_generation__delay=146,
)

function hpsvary(::Type{SupRB}, hps_fixed, N)
    return (;
        # Additional stuff that may be helpful to keep track of but isn't
        # directly a model hyperparameter at the Julia level.
        info=(;),
        # The actual hyperparameters.
        #
        # See https://github.com/heidmic/suprb/issues/167 .
        hps_vary=(;
            rule_generation__mutation__sigma_factor=mkscale_minmax(
                # TODO Does 0.0 really make sense for this?
                0.0f0,
                1.0f0,
            ),
            rule_generation__init__fitness__alpha=mkscale_minmax(
                0.01f0,
                0.2f0,
            ),
            solution_composition__crossover=mkscale_discrete([
                :NPoint,
                :Uniform,
            ]),
            solution_composition__crossover__crossover_rate=mkscale_minmax(
                0.7f0,
                1.0f0,
            ),
            solution_composition__crossover__n=mkscale_discrete(1:10),
            solution_composition__init__p=mkscale_minmax(0.3f0, 0.8f0),
        ),
    )
end
