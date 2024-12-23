import RunRSLBench.XCSF: XCSFRegressor, XCSFResult
XCSF = XCSFRegressor

hpsfixed(::Type{XCSF}, N; testonly=false) = NamedTuple(
    # Note that this is still a `Dict` because earlier code used `Dict`s.
    Dict(
        # Whether to seed the population with random rules.
        :pop_init => true,
        # Number of trials to execute for each xcs.fit(). We just take a large
        # number and hope that XCSF converges.
        :max_trials => ifelse(testonly, 10, 200000),
        # Maximum population size.
        # Note that we do not hyperparameter optimize `pop_size` because that
        # would be unfair. We will instead choose 4 fixed values.
        :pop_size => begin
            @warn "pop_size is fixed"
            800
        end,
        # Whether to perform action set subsumption.
        :set_subsumption => true,
        # Minimum experience of a rule to become a subsumer.
        :theta_sub => 100,
        :loss_func => "mae",
        # Rule error below which accuracy is set to 1.
        # e0=0.01,
        # Accuracy offset for rules with error above e0 (1=disabled).
        :alpha => 0.1,
        # Accuracy slope for rules with error above e0.
        # nu=5,
        # Learning rate for updating error, fitness, and set size.
        # beta=0.1,
        # Rate of fitness-worst rules with an increased deletion probability.
        :delta => 0.1,
        # Minimum experience before fitness used in probability of deletion.
        :theta_del => 20,
        # Initial rule fitness.
        :init_fitness => 0.01,
        # Initial rule error.
        :init_error => 0.0,
        # Parental selection.
        :ea_select_type => "tournament",
        # Fraction of set size for tournament parental selection.
        :ea_select_size => 0.4,
        # Average set time between EA invocations.
        :ea_theta_ea => 50,
        # Number of offspring to create each EA invocation (use multiples of 2).
        :ea_lambda => 2,
        # Probability of applying crossover.
        :ea_p_crossover => 0.8,
        # Rate to reduce offspring error by (1=disabled).
        :ea_err_reduc => 1.0,
        # Rate to reduce offspring fitness by (1=disabled).
        :ea_fit_reduc => 0.1,
        # Whether to try and subsume offspring rules.
        :ea_subsumption => true,
        # Whether to reset offspring predictions instead of copying.
        :ea_pred_reset => false,
        # Minimum spread of conditions randomly generated during population
        # initialization or covering.
        # condition_spread_min=0.2,
        # Minimum value of each input space dimension (use min-max
        # normalization!) including some wiggle room for the GA.
        :x_min => begin
            @warn "Am using wiggle room for XCSF, reconsider this"
            -0.1
        end,
        # Maximum value of each input space dimension (use min-max
        # normalization!) including some wiggle room for the GA.
        :x_max => 1.1,
    ),
)

function hpsvary(::Type{XCSF}, hps_fixed, N)
    return (;
        # Additional stuff that may be helpful to keep track of but isn't
        # directly a model hyperparameter at the Julia level.
        info=(;),
        # The actual hyperparameters.
        hps_vary=(;
            e0=mkscale_geo(0.01f0, 0.2f0),
            # TODO Consider even higher beta values as well?
            beta=mkscale_geo(0.001f0, 0.3f0),
            nu=mkscale_discrete(collect(1:10)),
            # Note that the actual maximum spread possible is 0.6 since XCSF's
            # conditions are allowed to be in [-0.1, 1.1] to allow some wiggle
            # room for the GA (data is in [0.0, 1.0] only).
            condition_spread_min=mkscale_minmax(0.01f0, 0.5f0),
        ),
    )
end

"""
The rate of overall fitness progress that has been made during the last
`rate_iters * n_iter` iterations.

# Arguments

- `rate_iters::Real=0.1`: Rate in [0, 1] of total iterations to consider
  (rounded up and at least 1). `0.1` means that we consider the 10% last
  iterations.
"""
function convergencescore(::XCSF, model::XCSFResult; rate_iters::Real=0.1)
    iterfitness = model.pymodel.get_metrics()["train"]

    # TODO Reduce duplication with SupRB
    n_iter = length(iterfitness)

    # How many iterations to consider, at least 1.
    niter = max(ceil(Int, rate_iters * n_iter), 1)

    # XCSF requires `abs` here because `fitness` (measured by MSE) is not
    # monotonous.
    return abs(iterfitness[end] - iterfitness[end - niter]) /
           (maximum(iterfitness) - minimum(iterfitness) + nextfloat(0.0f0))
end
