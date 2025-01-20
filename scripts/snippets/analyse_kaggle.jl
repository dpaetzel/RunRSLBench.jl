using CSV
using DataFrames
using DataFramesMeta
using StatsBase

df = DataFrame(CSV.File("/home/david/archive/kaggle_datasets.csv"))

@chain df begin
    @subset :downloads .>= quantile(:downloads, 0.9)
end
