using RunRSLBench.Experiments

function analyse()
    df = loadfinals()

    Main.@infiltrate
    return error("Infiltrated")
end
