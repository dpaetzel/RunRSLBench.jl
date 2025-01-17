module Plots

using RunRSLBench.Experiments

export args_poly_condset,
    pretty, prettydict, prettyval, gridindices, set_mytheme!, plotvsdgp

args_poly_condset = (;
    color=:transparent,
    strokewidth=2,
    cycle=Cycle([:strokecolor => :color, :linestyle]; covary=true),
)

prettydict = Dict(
    :DX => raw"\mathcal{D}_\mathcal{X}",
    :rate_coverage_min => raw"r_{\text{cov min}}",
    :K => raw"K",
    :spread_min => raw"s_{\text{min}}",
    :mean_beta => raw"\mu_s",
    :rate_var_beta => raw"\rho_s",
    :rate_overlap => raw"r_{\text{over}}",
    :a => raw"\alpha_s",
    :b => raw"\beta_s",
    :mean_spread => raw"s_{\text{min}} + \mu_s",
    :volume_mean => raw"\overline{V}",
    :rate_coverage => raw"r_{\text{cov}}",
    :spread_d => raw"s_{d}",
)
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

end
