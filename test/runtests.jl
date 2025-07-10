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
