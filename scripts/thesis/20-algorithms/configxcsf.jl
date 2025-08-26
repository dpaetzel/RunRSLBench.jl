import RunRSLBench.XCSF: XCSFRegressor, XCSFResult
XCSF = XCSFRegressor

hpsfixed(::Type{XCSF}, variant, N; testonly=false) = NamedTuple(
    # Note that this is still a `Dict` because earlier code used `Dict`s.
    Dict(
        # Whether to seed the population with random rules.
        :pop_init => true,
        # Number of trials to execute for each xcs.fit(). We just take a large
        # number and hope that XCSF converges.
        :max_trials => ifelse(testonly, 10000, 1000000),
        # Maximum population size.
        # Note that we do not hyperparameter optimize `pop_size` because that
        # would be unfair. We will instead choose 4 fixed values.
        :pop_size =>
            isnothing(variant) ? 400 :
            parse(Int, Base.match(r"N(.*)", variant)[1]),
        # Whether to perform action set subsumption.
        :set_subsumption => true,
        # `theta_sub = factor_theta_sub / beta` is the minimum experience
        # required for a rule to be allowed to become a subsumer.
        # :factor_theta_sub => 10,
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
        # Conservative parameters (as in “rather fast prune only a little bit
        # than too much”) for the fast pruning filter.
        :fastprune_threshold_factor => 1.0,
        :fastprune_max_evals => 10,
    ),
)

function hpsvary(::Type{XCSF}, variant, hps_fixed, DX, N)
    return (;
        # Additional stuff that may be helpful to keep track of but isn't
        # directly a model hyperparameter at the Julia level.
        info=(;),
        # The actual hyperparameters.
        hps_vary=(;
            e0=mkscale_geo(0.001f0, 0.1f0),
            # Smaller beta values mean more updates are necessary until lomos
            # are sensible (i.e. until bias has decayed). Higher beta values
            # means lomos jump around more (i.e. higher variance).
            beta=mkscale_log(1e-4, 0.2),
            # Typical is something like theta_sub≈100. For beta=0.1 this means
            # that factor_theta_sub=10. The number of updates required for
            # the bias of the estimates to be low depends on the learning rate β
            # (as does the final estimate variance, which may be considerable
            # for higher β).
            #
            # You can test that this is a roughly sensible range by:
            #
            # julia> hps = (;beta=mkscale_geo(1e-3, 0.2), factor_theta_sub=mkscale_minmax(3.0, 13.0));
            # julia> df = DataFrame(configurations(hps));
            # julia> df[!, :theta_sub] .= df.factor_theta_sub ./ df.beta;
            # julia> df
            # julia> hist(df.theta_sub)
            #
            # Some of the values may be quite high but that essentially
            # translates to “do seldomly use subsumption”.
            factor_theta_sub=mkscale_minmax(3.0, 13.0),
            # This is chosen much more conservative than factor_theta_sub (both
            # of them are factors of 1/β).
            fastprune_threshold_factor=mkscale_minmax(1.0, 10.0),
            # urbanowicz2017
            nu=mkscale_minmax(1.0, 10.0),
            # Note that the actual maximum spread possible is 0.6 since XCSF's
            # conditions are allowed to be in [-0.1, 1.1] to allow some wiggle
            # room for the GA (data is in [0.0, 1.0] only).
            condition_spread_min=mkscale_minmax(0.01, 0.5),
        ),
    )
end
