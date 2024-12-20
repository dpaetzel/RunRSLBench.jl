# Old, without my MLJ interface.
#
# using PyCall
#
# sklearn_tree = pyimport("sklearn.tree")
#
# N = 300
# X = rand(3, N)
# y = rand(N)
# model = sklearn_tree.DecisionTreeRegressor().fit(X', y)
# display(model)

using Distributions
using KittyTerminalImages
using LaTeXStrings
using MLJ
using MetaGraphsNext
using RSLModels.Intervals
using RSLModels.LocalModels
using RSLModels.Models
using RSLModels.ScoresLiterate
using Random
using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.RuleSupport
using RunRSLBench.SklearnDT
using RunRSLBench.SklearnDT.Utils
using Serialization

function doit()
    @info "Loading DGP …"
    dgp = Experiments.dgps(["642460"])[1][1, "dgp"]
    DX = dimensions(dgp)
    N = 300
    rng_data = Random.Xoshiro(1)
    X, _y = draw_data(rng_data, dgp, N)
    X = MLJ.table(X')
    X_test, y_test = draw_data(rng_data, dgp, 10)
    X_test = MLJ.table(X_test')

    # Ugly, but we need standardized `y` and since we inspect models directly,
    # we don't want to do the TransformedTargetModel stuff.
    machstand = machine(Standardizer(), _y)
    fit!(machstand; verbosity=0)
    ystand = MLJ.transform(machstand, _y)

    K_max = 128
    for (usemaxdepth) in [false, true]
        if usemaxdepth
            @info "Using max_depth …"
        else
            @info "Using max_leaf_nodes …"
        end

        # Unpruned DT.
        model = DTRegressor(;
            max_depth=usemaxdepth ? ceil(Int, log2(K_max)) + 1 : nothing,
            max_leaf_nodes=!usemaxdepth ? K_max : nothing,
            rng=1,
            ccp_alpha=0.0,
        )
        mach = machine(model, X, ystand)
        fit!(mach)

        # Pruned DT.
        model_pruned = DTRegressor(;
            max_depth=usemaxdepth ? log2(K_max) : nothing,
            max_leaf_nodes=!usemaxdepth ? K_max : nothing,
            rng=1,
            ccp_alpha=0.01,
        )
        mach_pruned = machine(model_pruned, X, ystand)
        fit!(mach_pruned)

        fitresult = fitted_params(mach)
        fitresult_pruned = fitted_params(mach_pruned)

        # Unpruned tree using `max_leaf_nodes` should exhaust maximum allowed
        # number of rules.
        if !usemaxdepth
            @assert fitresult.tree_.n_leaves == K_max
        end

        graph = Utils.tograph(fitresult)
        graph_pruned = Utils.tograph(fitresult_pruned)

        @info "Unpruned"
        fig = Utils.plotdt(graph)
        display(fig)
        println()
        @info "Pruned"
        fig = Utils.plotdt(graph_pruned)
        display(fig)
        println()

        # This not working because pruning seems to rename the nodes to only use
        # indices up to node_count.
        # for e in edges(graph_pruned)
        #     if e ∉ edges(graph)
        #         @error "$e"
        #     end
        # end

        # Check whether the unpruned DT is part of the pruned DT. Don't trust
        # these things.
        #
        # This only checks inner nodes but I think that is enough to satisfy my
        # paranoia.
        #
        # There MUST be a better way to get these vectors.
        nodes = getindex.(Ref(graph), collect(MetaGraphsNext.labels(graph)))
        nodes_pruned =
            getindex.(
                Ref(graph_pruned),
                collect(MetaGraphsNext.labels(graph_pruned)),
            )
        for node in filter(x -> haskey(x, :feature), nodes_pruned)
            if node ∉ nodes_pruned
                @error "$node in pruned but not in unpruned DT"
            end
        end

        fig = Figure(; size=(600, 900))

        nnodesmaxmax = fitresult.tree_.node_count
        idxs = gridindices(nnodesmaxmax + 1)
        ax = Axis(fig[idxs[1]...]; title="DGP")
        for cond in dgp.conditions
            poly!(ax, cond; args_poly_condset...)
        end
        disss = []
        maes = []
        for (idx, nnodesmax) in zip(idxs[2:end], 1:nnodesmaxmax)
            local model =
                convert(Models.Model{Float32}, fitresult; nnodesmax=nnodesmax)
            ypred = output_mean(model, Tables.matrix(X)')
            push!(maes, MLJ.mae(ystand, ypred))

            diss = ScoresLiterate.dissim(
                dgp.conditions,
                model.conditions,
                Tables.matrix(X)',
            )
            push!(disss, diss)

            if nnodesmax <= 8
                local ax = Axis(
                    fig[idx...];
                    title=L"n_\text{iter}=%$nnodesmax,\ \Delta=%$(round(diss, digits=2))",
                )
                for cond in model.conditions
                    poly!(ax, cond; args_poly_condset...)
                end
            end
        end

        ax = Axis(fig[(end + 1):(end + 2), 1:(end - 1)])
        Utils.plotdt!(ax, graph)

        # Plot final condset as well.
        model_final = convert(Models.Model{Float32}, fitresult)
        condset = model_final.conditions
        diss =
            ScoresLiterate.dissim(dgp.conditions, condset, Tables.matrix(X)')
        ax = Axis(
            fig[end - 1, end];
            title=L"n_\text{iter}=%$(fitresult.tree_.node_count),\ \Delta=%$(round(diss, digits=2))",
        )
        for cond in condset
            poly!(ax, cond; args_poly_condset...)
        end

        # TODO Check mach's MAE for being the same as maes[end], see assertion below for pruned

        # Now add the pruning step to the dissim and the MAE plots.
        model_final_pruned = convert(Models.Model{Float32}, fitresult_pruned)
        condset_pruned = model_final_pruned.conditions
        diss_pruned = ScoresLiterate.dissim(
            dgp.conditions,
            condset_pruned,
            Tables.matrix(X)',
        )
        ypred_pruned = predict(mach_pruned, X)
        mae_pruned = MLJ.mae(ystand, ypred_pruned)

        # More sanity checking (does the conversion to Models.Model work correctly?).
        ypred_pruned_rslmodel =
            output_mean(model_final_pruned, Tables.matrix(X)')
        @assert ypred_pruned ≈ ypred_pruned_rslmodel
        # mae_pruned_rslmodel = MLJ.mae()

        ax1 = Axis(
            fig[end, end];
            xticks=[1, round(Int, length(disss) / 2), length(disss)],
            ylabel="MAE",
            xlabel=L"n_{\text{iter}}",
            limits=(nothing, (0, 1)),
            # yscale=log10,
        )
        ax2 = Axis(
            fig[end, end];
            ylabel=L"\Delta",
            yaxisposition=:right,
            # yscale=tenth,
        )
        hidespines!(ax2)
        hidexdecorations!(ax2)
        hideydecorations!(ax1; label=false, ticks=false, ticklabels=false)
        hideydecorations!(ax2; label=false, ticks=false, ticklabels=false)
        ndata = length(disss)
        plt! = if ndata <= 30
            scatterlines!
        else
            lines!
        end
        plt1 = plt!(
            ax1,
            1:ndata,
            maes;
            label="MAE",
            color=1,
            colormap=Makie.wong_colors(),
            colorrange=(1, 7),
        )
        plt2 = plt!(
            ax2,
            1:ndata,
            disss;
            label=L"\Delta",
            color=2,
            colormap=Makie.wong_colors(),
            colorrange=(1, 7),
        )
        # Add pruning step.
        scatter!(
            ax1,
            ndata + 1,
            mae_pruned;
            color=1,
            colormap=Makie.wong_colors(),
            colorrange=(1, 7),
            marker='+',
        )
        scatter!(
            ax2,
            ndata + 1,
            diss_pruned;
            color=2,
            colormap=Makie.wong_colors(),
            colorrange=(1, 7),
            marker='+',
        )
        Legend(
            fig[end + 1, end],
            [plt1, plt2],
            ["MAE", L"\Delta"];
            backgroundcolor=:transparent,
            tellheight=false,
            tellwidth=false,
            # margin=(10, 10, 10, 10),
            halign=:center,
            valign=:top,
            orientation=:horizontal,
        )
        Label(
            fig[end, 1:(end - 1)],
            LaTeXString(
                "Final MAE: $(round(mae_pruned, digits=2)), " *
                raw"Final $\Delta$: " *
                string(round(diss_pruned; digits=2)),
            );
            justification=:left,
            tellheight=false,
            tellwidth=false,
        )

        display(fig)
        println()
        fpath = safesave(
            plotsdir("test_sklearn", savename((; usemaxdepth), "pdf")),
            fig,
        )
    end
    return nothing
end
