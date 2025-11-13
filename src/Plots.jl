module Plots

using CairoMakie

using RunRSLBench.Experiments

export add_dgpidx!,
    args_poly_condset,
    pretty,
    prettydict,
    prettyval,
    gridindices,
    set_mytheme!,
    plotvsdgp

args_poly_condset = (;
    color=:transparent,
    strokewidth=2,
    cycle=Cycle([:strokecolor => :color, :linestyle]; covary=true),
)

prettydict = Dict(
    :DX => raw"D_\mathcal{X}",
    :rate_coverage_min => raw"r_{\text{cov min}}",
    :K => raw"K",
    # :spread_min => raw"s_{\text{min}}",
    :mean_beta => raw"\mu_s",
    :rate_var_beta => raw"\sigma_s^2",
    :rate_overlap => raw"r_{\text{over}}",
    :a => raw"\alpha_s",
    :b => raw"\beta_s",
    # :mean_spread => raw"s_{\text{min}} + \mu_s",
    :volume_mean => raw"\overline{V}",
    :rate_coverage => raw"r_{\text{cov}}",
    :spread_d => raw"\sigma_{d}",
    # XCSF parameters.
    :nu => raw"\nu",
    :e0 => raw"\epsilon_0",
    :beta => raw"\beta",
    :factor_theta_sub => raw"c_{\theta_\text{sub}}",
    :condition_spread_min => raw"s_{0}",
    :fastprune_threshold_factor => raw"c_{\text{prune}}",
    # DT parameters.
    :min_samples_leaf => raw"n_\text{min samples leaf}",
    :min_samples_split => raw"n_\text{min samples split}",
    :max_leaf_nodes => raw"n_\text{max leaves}",
    :ext_rate_ccp_alpha => raw"r_\text{ccp \alpha}",
    :ext_logq_min_impurity_decrease => raw"q_\text{min impurity decrease}",
    :ext_min_samples_split_above_minimum =>
        raw"n_\text{min samples split > min}",
    # MGA parameters.
    :recomb_rate => raw"p_\text{X}",
    :mutate_p_struct => raw"p_\mu^{(struct)}",
    :mutate_rate_std_wiggles => raw"r_{\sigma wiggle}",
    :mutate_p_copy => raw"p_\mu^{(copy)}",
    :mutate_ncopies => raw"n_\mu^{(copy)}",
    :fiteval => "Fitness Function",
    "NegAIC" => "AICc",
    "WeightedSum" => "MAE with Soft-capped Rule Penalty",
)
pretty_nolatex(var) = prettydict[var]
pretty(var) = L"%$(prettydict[var])"
prettyval(var, val) = L"%$(prettydict[var]) = %$val"
prettyval(var) = val -> L"%$(prettydict[var]) = %$val"

"""
Returns grid indices such that the left corner is left free and there are 3 columns.
"""
function gridindices(nelements; ncolumns=3)
    indices = []
    # Calculate the number of full rows and the remaining elements.
    nrows_full, rem_elements = divrem(nelements, ncolumns)

    # Fill full rows first.
    for row in 1:nrows_full
        for col in 1:ncolumns
            push!(indices, (row, col))
        end
    end

    # Fill last row with remaining elements.
    row_last = nrows_full + 1
    for col in (1 + max(0, ncolumns - rem_elements)):ncolumns
        push!(indices, (row_last, col))
    end

    return indices
end

function set_mytheme!()
    # https://github.com/MakieOrg/AlgebraOfGraphics.jl/issues/245
    AOG.set_aog_theme!()
    update_theme!(theme_latexfonts())
    update_theme!(
        Theme(;
            Axis=(;
                xticklabelfont=:regular,
                yticklabelfont=:regular,
                titlefont=:bold,
                xlabelfont=:bold,
                ylabelfont=:bold,
            ),
            Legend=(; labelfont=:regular, titlefont=:bold),
            Colorbar=(; labelfont=:regular, ticklabelfont=:regular),
        ),
    )
    return update_theme!(;
        size=(600, 400),
        figure_padding=0,
        # palette=(; colors=:seaborn_colorblind),
        # https://docs.makie.org/stable/explanations/figure#Matching-figure-and-font-sizes-to-documents
        pt_per_unit=1,
        fontsize=12,
    )
end

function plotvsdgp(dgp, condset)
    fig = Figure(; size=(600, 300))
    ax = Axis(fig[1, 1])
    for cond in dgp.conditions
        poly!(ax, cond; args_poly_condset...)
    end
    ax = Axis(fig[1, 2])
    for cond in condset
        poly!(ax, cond; args_poly_condset...)
    end
    # if gethostname() == "anaxagoras"
    #     display(current_figure())
    #     println()
    #     @warn "Skipping storing condset plot on anaxagoras …"
    # else
    #     mktempdir() do path
    #         fpath = path * "/condset.pdf"
    #         CairoMakie.save(fpath, fig)
    #         logartifact(mlf, mlfrun, fpath)
    #         return nothing
    #     end
    # end
    return fig
end

function dominates(va, vb; mode=:minimize)
    length(va) == length(vb) ||
        throw(ArgumentError("Vectors must have the same length"))

    at_least_one_better = false
    if mode == :minimize
        for (a, b) in zip(va, vb)
            if a > b
                return false
            end
            at_least_one_better |= (a < b)
        end
    elseif mode == :maximize
        for (a, b) in zip(va, vb)
            if a < b
                return false
            end
            at_least_one_better |= (a > b)
        end
    else
        throw(ArgumentError("Unsupported mode $mode"))
    end
    return at_least_one_better
end

"""
Return a BitVector marking dominated items. I.e. `vs[.!dominated(vs)]` are the
nondominated items in `vs`.
"""
function dominated(vs; mode=:minimize)
    n = length(vs)
    domd = falses(n)
    for i in 1:n
        if domd[i]
            continue
        end

        for j in 1:n
            if dominates(vs[j], vs[i]; mode)
                domd[i] = true
                break
            end
        end
    end
    return domd
end

@recipe(ParetoFront) do scene
    # Note that other than `merge(::NamedTuple, ::NamedTuple)`, merging of
    # `Attributes` prioritizes earlier arguments (hence the specific settings
    # come first). Also see https://github.com/MakieOrg/Makie.jl/issues/4419 .
    return merge(
        Attributes(;
            compare=(<),
            bestx=nothing,
            besty=nothing,
            marker=:dtriangle,
            markerdom='x',
            # linestyle=:solid,
            # color=Makie.automatic,
            xjitterfactor=0.0,
            yjitterfactor=0.0,
        ),
        default_theme(scene, ScatterLines),
    )
end

function Makie.plot!(
    pfront::ParetoFront{
        <:Tuple{AbstractVector{<:Real},AbstractVector{<:Real}},
    },
)
    x = pfront[1][]
    y = pfront[2][]
    compare = pfront.compare[]
    bestx = pfront.bestx[]
    besty = pfront.besty[]
    linestyle = pfront.linestyle[]
    marker = pfront.marker[]
    markerdom = pfront.markerdom[]
    color = pfront.color[]
    xjitterfactor = pfront.xjitterfactor[]
    yjitterfactor = pfront.yjitterfactor[]

    # Sort for later stairs plot.
    perm = sortperm(x)
    x = x[perm]
    y = y[perm]

    # 2D vectors that represent the objects' values in the 2 dimensions.
    vs = collect(zip(x, y))

    # Set of indexes into `vs` that point to non-dominated objects.
    dominated_ = dominated(vs)

    sct = scatter!(pfront, x[.!dominated_], y[.!dominated_]; marker, color)
    stairs!(
        pfront,
        x[.!dominated_],
        y[.!dominated_];
        step=:post,
        color,
        linestyle,
    )
    xjitter =
        xjitterfactor .* (maximum(x) - minimum(x)) .*
        rand(length(x[dominated_]))
    yjitter =
        yjitterfactor .* (maximum(y) - minimum(y)) .*
        rand(length(y[dominated_]))
    scatter!(
        pfront,
        x[dominated_] .+ xjitter,
        y[dominated_] .+ yjitter;
        marker=markerdom,
        color,
        alpha=0.5,
    )

    if !isnothing(bestx) && !isnothing(besty)
        # Most of the time this is a single value repeated often but just be careful.
        bestxy = unique(zip(bestx, besty))
        # `unzip`, see https://stackoverflow.com/a/53645744 .
        bestx, besty =
            map(x -> getfield.(bestxy, x), fieldnames(eltype(bestxy)))
        scatter!(pfront, float(bestx), float(besty); marker=marker)
    end

    return nothing
end

struct AesParetoBest <: AOG.Aesthetic end

function AOG.aesthetic_mapping(::Type{ParetoFront}, ::AOG.Normal, ::AOG.Normal)
    return AOG.dictionary([
        1 => AOG.AesX,
        2 => AOG.AesY,
        :bestx => AesParetoBest,
        :besty => AesParetoBest,
        :marker => AOG.AesMarker,
        :color => AOG.AesColor,
        :markerdom => AOG.AesMarker,
        :linestyle => AOG.AesLineStyle,
    ])
end

# This passthrough is apparently required, I get a dispatch error otherwise (but
# I did not found it documented anywhere). (AOG's code does passthrough for
# `AesContourColor`, `AesABIntercept` and `AesABSlope` as well)
AOG.full_rescale(data, aes::Type{AesParetoBest}, scale::AOG.ContinuousScale) =
    data

function gridit(
    f,
    fig,
    df;
    col=:DX,
    row=:rate_coverage_min,
    linkxaxes=:all,
    linkyaxes=:all,
    xlabel="",
    ylabel="",
    axis=(;),
)
    cols = sort(unique(df[:, col]))
    rows = sort(unique(df[:, row]))

    gplots = fig[1:length(rows), 1:length(cols)] = GridLayout()

    for (idx_col, vcol) in enumerate(cols)
        for (idx_row, vrow) in enumerate(rows)
            # ax = Axis(fig[idx_row, idx_col]; axis...)
            ax = Axis(gplots[idx_row, idx_col]; axis...)
            let df = (@chain df begin
                    @subset $col .== vcol .&& $row .== vrow
                end)
                f(ax, df)
            end
        end
    end

    # Link axes.

    if linkyaxes == :row
        for (idx_row, vrow) in enumerate(rows)
            linkyaxes!(
                filter(
                    c -> typeof(c) == Axis,
                    contents(gplots[idx_row, :]),
                )...,
            )
        end
        # Remove tick labels.
        for idx_col in 2:length(cols)
            for ax in contents(gplots[:, idx_col])
                ax.yticklabelsvisible = false
            end
        end
    elseif linkyaxes == :all
        linkyaxes!(filter(c -> typeof(c) == Axis, contents(gplots[:, :]))...)
        # Remove tick labels.
        for idx_col in 2:length(cols)
            for ax in contents(gplots[:, idx_col])
                ax.yticklabelsvisible = false
            end
        end
    end

    if linkxaxes == :col
        for (idx_col, vcol) in enumerate(cols)
            linkxaxes!(
                filter(
                    c -> typeof(c) == Axis,
                    contents(gplots[:, idx_col]),
                )...,
            )
        end
        # Remove tick labels.
        for idx_row in 1:(length(rows) - 1)
            for ax in contents(gplots[idx_row, :])
                ax.xticklabelsvisible = false
            end
        end
    elseif linkxaxes == :all
        linkxaxes!(filter(c -> typeof(c) == Axis, contents(gplots[:, :]))...)
        # Remove tick labels.
        for idx_row in 1:(length(rows) - 1)
            for ax in contents(gplots[idx_row, :])
                ax.xticklabelsvisible = false
            end
        end
    end

    # Add plot labels.

    Label(gplots[:, 0], ylabel; rotation=pi / 2, padding=(0, -10, 0, 0))

    Label(gplots[end + 1, :], xlabel; padding=(0, 0, 0, -10))

    for (idx_col, vcol) in enumerate(cols)
        Label(
            gplots[0, idx_col],
            prettyval(col)(vcol);
            tellwidth=false,
            padding=(0, 0, -10, 0),
        )
    end

    for (idx_row, vrow) in enumerate(rows)
        Label(
            gplots[idx_row, length(cols) + 1],
            prettyval(row)(vrow);
            tellheight=false,
            rotation=-pi / 2,
            padding=(-10, 0, 0, 0),
        )
    end
end

"""
Add indices for the DGPs per `K` to be able to grid the plots properly (i.e. for
each combination of `DX`, `K` and `rate_coverage_min`, add an index that counts
DGPs from 1 to some number).
"""
function add_dgpidx!(df)
    seedmaps = @chain df begin
        @groupby ["params.dgp.DX", "params.dgp.rate_coverage_min", "params.dgp.K"]
        combine(_) do sdf
            # `unique` keeps the order so that the result is still sorted wrt
            # `rate_overlap`.
            uiae = unique(
                sort(sdf, "params.dgp.rate_overlap")[
                    :,
                    "params.dgp.sha_condset",
                ],
            )
            return (; seedmap=Dict(uiae .=> 1:length(uiae)))
        end
    end
    seedmaps = Dict(
        (
            seedmaps.var"params.dgp.DX" .=>
                seedmaps.var"params.dgp.rate_coverage_min" .=>
                    seedmaps.var"params.dgp.K"
        ) .=> seedmaps.seedmap,
    )
    @rtransform! df :idx_dgp =
        seedmaps[($"params.dgp.DX" => $"params.dgp.rate_coverage_min" => $"params.dgp.K")][$"params.dgp.sha_condset"]
    # Sanity check: For each `sha_condset`, the `idx_dgp` should always be the
    # same. Note that this does not check whether `idx_dgp` differs between
    # different `sha_condset` for the same `K`. This is checked by the below
    # more extensive sanity check which is rather expensive to compute.
    @chain df begin
        @groupby ["params.dgp.sha_condset", "idx_dgp"]
        combine(_) do sdf
            @assert length(unique(sdf.idx_dgp)) == 1
        end
    end
    if false
        # More extensive sanity check but it takes too long to run each time
        # since `sdf` is tens of thousands long.
        @chain df begin
            @groupby ["params.dgp.K"]
            combine(_) do sdf
                println(nrow(sdf))
                for (row1, row2) in combinations(eachrow(sdf), 2)
                    if row1.var"params.dgp.sha_condset" !=
                       row2.var"params.dgp.sha_condset"
                        @assert row1.var"idx_dgp" != row2.var"idx_dgp"
                    else
                        @assert row1.var"idx_dgp" == row2.var"idx_dgp"
                    end
                end
            end
        end
    end
    return df
end

end # module Plots
