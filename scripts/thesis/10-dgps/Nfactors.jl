using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

using LandscapeSimple

function Ns(Nfactors=[8, 16, 32, 64], DX=[2, 5, 9, 14])
    for Nfactor in Nfactors
        @show Nfactor
        # display(hcat(DX, Nfactor .* 2 .^ DX))
        display(hcat(DX, nextpow.(2, Nfactor .* 2 .^ DX)))
    end
end

function vis_density(Nfactors=[8, 16, 32, 64])
    DX = 2

    fig = Figure()
    for (idx, Nfactor) in enumerate(Nfactors)
        N = nextpow.(2, Nfactor .* 2 .^ DX)
        x1 = rand(N)
        x2 = rand(N)
        ax = Axis(fig[1, idx]; title="Nfactor=$Nfactor")
        scatter!(ax, x1, x2)

        ax = Axis(fig[2, idx])
        x = sobols(2; m=convert(Int, log2(N)))
        scatter!(ax, x[1, :], x[2, :])
    end
    display(fig)
    println()

    return nothing
end
