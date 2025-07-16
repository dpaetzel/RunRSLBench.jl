using Test

using DataFrames
using MGARegressors
import MLJ: MLJ
using RSLModels.Models
using RunRSLBench.RuleSupport
using RunRSLBench.SklearnDT
using RunRSLBench.SupRB
using RunRSLBench.XCSF

@testset "Common interface works" begin
    dgp = draw_model(4)
    X, y, _ = drawdata(dgp, 500)
    X = DataFrame(X', :auto)

    for model in [
        DTRegressor(; ccp_alpha=0.5, max_depth=4),
        SupRBRegressor(; n_iter=1),
        XCSFRegressor(; max_trials=1),
        # MGARegressor(; n_iter=1, init=:rejection),
    ]
        mach = MLJ.machine(model, X, y)
        MLJ.fit!(mach)
        fitresult = MLJ.fitted_params(mach)
        rprt = MLJ.report(mach)
        @test convergencescore(fitresult, rprt) >= 0.0

        let model = rsmodel(Float64, fitresult; xmin=0.0, xmax=1.0)
            @test model isa Models.Model
        end

        hstry = history(fitresult, rprt, X, y, dgp)
        @test all(hasproperty.(Ref(hstry), [:diss, :mae, :nrules, :rmse]))
    end
end

# TODO Add test for DT rule extraction: no intersections
# X, y, rest... = readdata(fname)
# mach = machine(DT(), X, y)
# fit!(mach)
# tree = fitted_params(mach).tree
# rs = rules(DT, mach.fitresult)
# for (i1, i2) in combinations(rs, 2)
#     if intersection(i1, i2) != nothing
#         println(i1)
#         println(i2)
#         println()
#         # @infiltrate
#     end
# end

using Test
using Random
using StatsBase
using RSLModels.Models: output_mean, draw_model
using RunRSLBench.Compaction

@testset "Compaction running means of AEs are correct" begin
    rng = Random.Xoshiro(35843248)
    dim = 5
    N = 2^dim * 128
    X = rand(rng, dim, N)
    y = rand(rng, N)

    for transform in [identity, y -> 2 .* y]
        model_orig = draw_model(dim; remove_final_fully_overlapped=false)

        (; model, mae_orig, mae_new) = compact(model_orig, X, y; transform)

        ypred_check = transform(output_mean(model, X))
        mae_new_check = mean(abs.(y .- ypred_check))
        @test mae_new ≈ mae_new_check
    end
end

@testset "RuleSupport for XCSF works" begin
    # Note that this also tests whether array contiguity is handled correctly
    # when giving data to XCSF, see note in XCSF's MLJ.predict definition.
    let N = 1000,
        DX = 2,
        X = rand(N, DX),
        X = DataFrame(X, :auto),
        y = randn(N)

        model = XCSFRegressor(;
            max_trials=10,
            rng=Random.Xoshiro(12341248787),
            pop_size=10,
        )
        mach = MLJ.machine(model, X, y)
        MLJ.fit!(mach; verbosity=0)
        fitresult = MLJ.fitted_params(mach)

        rsm = rsmodel(Float64, fitresult; xmin=model.x_min, xmax=model.x_max)

        y_rsm = output_mean(rsm, Tables.matrix(X)')
        y_mach = MLJ.predict(mach, X)

        @test all(y_rsm .≈ y_mach)
    end
end
