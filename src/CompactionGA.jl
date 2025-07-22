"""
    compact_ga(model, X, y;
               transform                = identity,
               factor_max_mae_growth    = 1.01,
               popsize                  = 100,
               ngen                     = 200,
               cx_rate                  = 0.7,
               mut_rate                 = 0.01,
               elitism                  = 1,
               patience                 = 50,
               rng                      = Random.default_rng(),
               verbosity                = 0)

Genetic-algorithm compaction of a rule set. Each individual encodes the set of
*active* rules as a BitVector (1 = keep, 0 = drop). Default rules are forced to
1.

Primary objective: minimize the number of non-default rules while keeping
`MAE ≤ factor_max_mae_growth * mae_orig`. Among feasible individuals, MAE is a
tie-breaker. Infeasible individuals are penalized with infinite fitness.

Returns `(model, mae_orig, mae_new)`.

Note that the actual population size is `popsize + elitism`.
"""
function compact_ga(
    model,
    X,
    y;
    transform=identity,
    factor_max_mae_growth=1.01,
    popsize=100,
    ngen=200,
    cx_rate=0.7,
    mut_rate=0.01,
    elitism=2,
    patience=50,
    rng=Random.default_rng(),
    init_p_active=0.5,
    verbosity=0,
)
    if popsize % 2 != 0
        throw(ArgumentError("`popsize` must be divisible by 2"))
    end

    N = length(y)
    nrules = length(model.conditions)

    # Precompute full matching matrix.
    M = Models.match(model, X)
    @assert size(M) == (N, nrules)

    ypred_full = transform(output_mean(model, X; matching_matrix=M))
    ae_full = abs.(y .- ypred_full)
    mae_orig = mean(ae_full)
    mae_limit = factor_max_mae_growth * mae_orig

    # Identify default rules, lock them ON forever.
    isdefault = map(c -> c.isdefault, model.conditions)
    idx_default = findall(isdefault)
    n_nondefault = nrules - length(idx_default)

    # Return (primary, secondary), mae where
    #
    # - primary = #active_nondefault (smaller is better)
    # - secondary = MAE or Inf (smaller is better).
    # - mae = actual MAE (useful if secondary == Inf)
    #
    # If infeasible, return (Inf, Inf).
    function fitness(mask::BitVector)
        # Fast fail: if any default was dropped (shouldn't happen if we
        # enforce), penalize.
        if any(!mask[i] for i in idx_default)
            return (Inf, Inf), Inf
        end

        # Avoid degenerate case: keep at least 1 non-default if there is any.
        if n_nondefault > 0 && count(mask .& .!isdefault) == 0
            return (Inf, Inf), Inf
        end

        M_keep = @view M[:, mask]
        conds = @view model.conditions[mask]
        lomos = @view model.local_models[mask]
        model_sub =
            typeof(model)(conds, lomos; x_min=model.x_min, x_max=model.x_max)

        ypred = transform(output_mean(model_sub, X; matching_matrix=M_keep))
        mae = mean(abs.(y .- ypred))

        if mae > mae_limit
            return (Inf, Inf), mae
        end

        n_active_nondef = count(mask .& .!isdefault)
        return (n_active_nondef, mae), mae
    end

    function rand_mask(p_active=0.5)
        m = BitVector(trues(nrules))

        # Randomly flip some non-default bits off.
        for i in 1:nrules
            isdefault[i] && continue
            m[i] = rand(rng) < p_active
        end

        # Pay O(K) to ensure that we don't accidentally switched off default
        # rules.
        for i in idx_default
            m[i] = true
        end
        # TODO Only check default rule activation once and not in each operator

        return m
    end

    """
    Copies both arguments!
    """
    function two_point_crossover(p1::BitVector, p2::BitVector)
        # Crossover points.
        a, b = sort(rand(rng, 1:nrules, 2))

        # Perform crossover.
        c1 = copy(p1)
        c2 = copy(p2)
        c1[a:b] = p2[a:b]
        c2[a:b] = p1[a:b]

        # Pay O(K) to ensure that we don't accidentally switched off default
        # rules.
        for i in idx_default
            c1[i] = true
            c2[i] = true
        end
        # TODO Only check default rule activation once and not in each operator

        return c1, c2
    end

    function mutate!(m::BitVector)
        for i in 1:nrules
            # Don't switch off default rules.
            isdefault[i] && continue
            if rand(rng) < mut_rate
                m[i] = !m[i]
            end
        end

        # Pay O(K) to ensure that we don't accidentally switched off default
        # rules.
        for i in idx_default
            m[i] = true
        end
        # TODO Only check default rule activation once and not in each operator

        return m
    end

    # Create data structures.
    popsize_actual = popsize + elitism
    population = Vector{BitVector}(undef, popsize_actual)
    fitvals = Vector{Tuple{Float64,Float64}}(undef, popsize_actual)
    maes = Vector{Float64}(undef, popsize_actual)

    # Initialize population.
    #
    # Include full mask as a baseline individual.
    population[1] = trues(nrules)
    # Initialize rest of population randomly.
    for i in 2:popsize_actual
        population[i] = rand_mask(init_p_active)
    end

    # Evaluate initial population.
    #
    # The first individual is the original model.
    best_mask = population[1]
    # Pay one eval for a sanity check.
    best_fit, best_mae = fitness(best_mask)
    @assert best_fit[1] == length(model.conditions) - length(idx_default)
    @assert best_fit[2] == mae_orig
    fitvals[1] = best_fit
    maes[1] = best_mae

    # Evaluate the remaining individuals.
    for i in 2:popsize_actual
        fitvals[i], maes[i] = fitness(population[i])
        if fitvals[i] < best_fit
            best_fit = fitvals[i]
            best_mae = maes[i]
            best_mask = population[i]
        end
    end

    ngens_without_improve = 0

    verbosity >= 10 &&
        @info "GA start: best (#rules, mae) = ($best_fit, $best_mae)"

    # Evolve!
    for gen in 1:ngen
        # Sort population by fitness.
        perm = sortperm(fitvals)
        # TODO May reduce copying by not assigning these and using …[perm]
        # everywhere below
        population = population[perm]
        fitvals = fitvals[perm]
        maes = maes[perm]

        newpop = similar(population)

        # Elitism.
        for i in 1:elitism
            newpop[i] = copy(population[i])
        end

        # Fill the rest
        for i in (elitism + 1):2:popsize_actual
            # Select 2 parents via tournament selection.
            idx1 = rand(rng, 1:popsize_actual)
            idx2 = rand(rng, 1:popsize_actual)
            p1 = if fitvals[idx1] <= fitvals[idx2]
                population[idx1]
            else
                population[idx2]
            end
            idx3 = rand(rng, 1:popsize_actual)
            idx4 = rand(rng, 1:popsize_actual)
            p2 = if fitvals[idx3] <= fitvals[idx4]
                population[idx3]
            else
                population[idx4]
            end

            # Perform crossover.
            c1, c2 = if rand(rng) < cx_rate
                # Note that this creates copies internally.
                two_point_crossover(p1, p2)
            else
                (copy(p1), copy(p2))
            end

            # Mutate.
            mutate!(c1)
            mutate!(c2)

            newpop[i] = c1
            newpop[i + 1] = c2
        end

        # TODO May consider to check for duplicates here and replace them but
        # not sure if really a problem

        population = newpop

        # Recompute fitness.
        for i in 1:popsize_actual
            fitvals[i], maes[i] = fitness(population[i])
        end

        # Update best and patience.
        idx_gen_best = argmin(fitvals)
        if fitvals[idx_gen_best] < best_fit
            best_fit = fitvals[idx_gen_best]
            best_mae = maes[idx_gen_best]
            best_mask = population[idx_gen_best]
            ngens_without_improve = 0
        else
            ngens_without_improve += 1
        end

        verbosity >= 10 &&
            @info "Gen $gen: best (#rules, mae) / mae_actual = $(best_fit) / $(best_mae)"

        if ngens_without_improve >= patience
            verbosity >= 5 &&
                @info "Early stop at gen $gen (no improvement for $patience gens)"
            break
        end
    end

    # Build final model
    conds = @view model.conditions[best_mask]
    lomos = @view model.local_models[best_mask]
    model_new =
        typeof(model)(conds, lomos; x_min=model.x_min, x_max=model.x_max)

    M_keep = @view M[:, best_mask]
    ypred_new = transform(output_mean(model_new, X; matching_matrix=M_keep))
    mae_new = mean(abs.(y .- ypred_new))

    verbosity >= 10 &&
        @info "Model size after GA: $(length(model_new.conditions))"

    return (; model=model_new, mae_orig, mae_new)
end
