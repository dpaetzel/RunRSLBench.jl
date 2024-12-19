module Utils

using CairoMakie
using GraphMakie
using GraphMakie.NetworkLayout
using Graphs
using MetaGraphsNext
using PyCall

using RunRSLBench.SklearnDT

export TREE_UNDEFINED

sklearn_tree = pyimport("sklearn.tree._tree")
const TREE_UNDEFINED = sklearn_tree.TREE_UNDEFINED

"""
Given a `sklearn.tree.DecisionTreeRegressor` Python object, transform it into a
Julia graph.
"""
function tograph(sklearndtr; nnodesmax=nothing)
    # If feature names are not set in `sklearndtr`, use names with pattern
    # `feature_*`.
    feature_names = if :feature_names_in_ in propertynames(sklearndtr)
        sklearndtr.feature_names_in
    else
        ["feature_$(i)" for i in 1:(sklearndtr.n_features_in_)]
    end

    # Input space dimensionality.
    dx = length(feature_names)
    nnodes = sklearndtr.tree_.node_count

    if isnothing(nnodesmax)
        nnodesmax = nnodes
    end

    # Have to add 1 because while the Python Arrays (with start index 0) were
    # transformed to Julia Arrays (start index 1), the contents of the Python
    # Arrays still point to the wrong indices. But only for values >= 0 because
    # values below zero have special meaning (e.g. TREE_UNDEFINED) and don't
    # serve as indices.
    #
    # I seem to have to copy this because I cannot change the Python object in
    # place.
    feature = copy(sklearndtr.tree_.feature)
    children_left = copy(sklearndtr.tree_.children_left)
    children_right = copy(sklearndtr.tree_.children_right)
    feature[feature .>= 0] .+= 1
    children_left[children_left .>= 0] .+= 1
    children_right[children_right .>= 0] .+= 1

    # Build a graph with as many nodes as the sklearn DT.
    graph = MetaGraph(
        DiGraph();
        # Discouraged but don't have a better idea.
        label_type=Int,
        vertex_data_type=Union{
            Nothing,
            @NamedTuple{feature::String, threshold::Float64},
            @NamedTuple{value::Float64},
        },
        edge_data_type=Int,
    )

    local stack::Vector{Tuple{Int,Int}} = [(1, 0)]

    depths = fill(-1, nnodes)
    isleaf = falses(nnodes)
    while length(stack) > 0
        idx_node, depth = pop!(stack)
        depths[idx_node] = depth
        # TODO Consider to check children_right and children_left for being -1
        # as well for consistency
        isleaf[idx_node] = feature[idx_node] == TREE_UNDEFINED
        # If either one of the children should be included, include them
        # both and keep this as a nonleaf.
        if !isleaf[idx_node] && (
            children_left[idx_node] <= nnodesmax ||
            children_right[idx_node] <= nnodesmax
        )
            graph[idx_node] = (;
                feature=feature_names[feature[idx_node]],
                threshold=sklearndtr.tree_.threshold[idx_node],
            )
            # Super stupid that I have to do this, but otherwise I cannot add
            # the edges. This gets overwritten when we get to the children (I
            # could likely refactor this to not have to overwrite but no time).
            graph[children_left[idx_node]] = nothing
            graph[children_right[idx_node]] = nothing
            graph[idx_node, children_left[idx_node]] = 1
            graph[idx_node, children_right[idx_node]] = 1
            push!(stack, (children_left[idx_node], depth + 1))
            push!(stack, (children_right[idx_node], depth + 1))
        else
            graph[idx_node] = (; value=sklearndtr.tree_.value[idx_node])
        end
    end
    return graph
end

mypretty(nt::@NamedTuple{value::Float64}) = string(round(nt.value; digits=3))
mypretty(nt::@NamedTuple{feature::String, threshold::Float64}) =
    "$(nt.feature) ≤ $(round(nt.threshold; digits=3))"
mypretty(nothing) = ""

function plotdt(graph)
    fig = Figure()
    ax = Axis(fig[1, 1])
    plotdt!(ax, graph)
    return fig
end

function plotdt!(ax, graph)
    # Can't use Buchheim layout if there's only one vertex in the graph, it seems.
    if nv(graph) > 1
        graphplot!(
            ax,
            graph;
            layout=Buchheim(),
            nlabels=([
                string(l) * ": " * mypretty(graph[l]) for l in labels(graph)
            ]),
        )
    else
        graphplot!(
            ax,
            graph;
            nlabels=([
                string(l) * ": " * mypretty(graph[l]) for l in labels(graph)
            ]),
        )
    end
    hidedecorations!(ax)
    hidespines!(ax)
    return ax
end

end # module
