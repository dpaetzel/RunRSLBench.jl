using RunRSLBench.Experiments
using RunRSLBench.HPO

df = loadhpo()
df2 = loadhpo()
_df = df
df = df2

# In seconds.
statduration(ds, f) = round(Int, round.(f(Dates.value.(ds))) / 1000)

@chain df begin
    @by ["params.algorithm", "params.variant"] begin
        :median = statduration($"duration", median)
        :iqr = string(
            "[",
            statduration($"duration", ds -> quantile(ds, 0.25)),
            ", ",
            statduration($"duration", ds -> quantile(ds, 0.75)),
            "]",
        )
    end
    sort
end

statduration(df2.duration, ds -> sum(ds) / 48)

@info "Summarizing across restarts, adding HPO objectives …"
df, (; obj1, obj2) = addhpoobj(df; sumrepsby=mean)

using CairoMakie

@info "Adding domination info …"
adddom!(df, [obj1, obj2]; maxconfigs)

@info "Adding config ranks …"
addranks!(df; maxconfigs)

let df = @rsubset df !$"hpo.isdominated"
    scatter(df[:, obj1], df[:, obj2]; alpha=0.3) |> display
    println()
    @show count(>(1), df[:, obj1]) / nrow(df)
    @show count(>(1), df[:, obj2]) / nrow(df)
    hist(df[:, obj1]) |> display
    println()
    hist(df[:, obj2]) |> display
    println()

    layers =
        AOG.data(df) *
        AOG.mapping(obj1, obj2; layout="params.algorithm") *
        AOG.visual(Scatter; alpha=0.3)
    fig = AOG.draw(layers)
    display(fig)
    println()
end

nconfigs = 64
maxconfigs = nconfigs

@info "Adding domination info …"
adddom!(df, [obj1, obj2]; maxconfigs)

@info "Adding config ranks …"
addranks!(df; maxconfigs)

@info "Computing top configs per algorithm × variant × dataset …"
df_topconfigs = @chain df begin
    # hpo.rank already considers both domination and objective value.
    @orderby $"hpo.rank"
    @groupby vcat(groupby_algvar, groupby_dgp)
    combine(first)
end

let df = @rsubset df2 $"params.algorithm" != "DT"
    layers =
        AOG.data(df) *
        AOG.mapping(
            "metrics.convscore";
            layout=("params.algorithm", "params.variant") => (*),
        ) *
        AOG.histogram()
    fig = AOG.draw(layers)
    display(fig)
    println()
end

df2 = loadhpo()
@chain df2 begin
    @rsubset $"params.algorithm" != "DT"
    @groupby ["params.algorithm", "params.variant"]
    @combine begin
        $"med" = median($"metrics.convscore")
        $"q08" = quantile($"metrics.convscore", 0.8)
        $"q09" = quantile($"metrics.convscore", 0.9)
    end
    sort
end

@chain df begin
    @by ["params.algorithm", "params.variant"] begin
        :leq5 = count(<=(5), $"metrics.nrules_incldefault") / nrow(df)
    end
    sort
end
