# Entanglement scaling of a hpc/RandomGoldenChain_HybridITE.jl sweep over (L, a), as in examples/GoldenChain.jl:
#   left   S̄(L/2) against L (log axis), one colour per a, with the fit S̄(L/2) = (c/6) ln(2L/π) + s₀ per a and the
#          clean-chain slope c = 7/10 (dashed, through the largest L of a = 1 if present, else of the first a)
#   right  the local slope c(L) = 6 ΔS̄(L/2) / Δln L between consecutive L, at the geometric mean of the two lengths
# Reads every observables file <DATA_DIR>/RandomGoldenChain_HybridITE/<tag>/L<L>/a<a>_obs.csv (written by
# hpc/observables_RandomGoldenChain_HybridITE.jl); unconverged points are drawn with open markers.
#
# Usage (from the repo root; the dashboard runs it on the laptop's data):
#   julia --project=examples hpc/plot_RandomGoldenChain_HybridITE.jl <tag>
# Environment (optional): DATA_DIR (default data), LMIN (smallest L in the fits, default all), AS (a values to draw,
#   space separated, default all)
# Output: plots/RandomGoldenChain_HybridITE_<tag>.png
using CairoMakie, Printf

const MODEL = "RandomGoldenChain_HybridITE"
length(ARGS) == 1 || error("usage: julia --project=examples hpc/plot_$MODEL.jl <tag>")
tag = ARGS[1]
root = joinpath(get(ENV, "DATA_DIR", "data"), MODEL, tag)
isdir(root) || error("no sweep $root")
Lmin = parse(Int, get(ENV, "LMIN", "0"))
a_sel = let s = strip(get(ENV, "AS", ""))
    isempty(s) ? nothing : parse.(Float64, split(s))
end

# Rows of every observables file: (L, a, S_mid, S_mid_err, converged)
rows = []
for Ldir in readdir(root), f in (isdir(joinpath(root, Ldir)) ? readdir(joinpath(root, Ldir)) : String[])
    endswith(f, "_obs.csv") || continue
    lines = filter(!isempty, readlines(joinpath(root, Ldir, f)))
    length(lines) >= 2 || continue
    d = Dict(zip(split(lines[1], ','), split(lines[2], ',')))
    push!(rows, (; L = parse(Int, d["L"]), a = parse(Float64, d["a"]), S = parse(Float64, d["S_mid"]),
                 err = parse(Float64, d["S_mid_err"]), converged = parse(Bool, d["converged"])))
end
isempty(rows) && error("no observables under $root")
as = sort(unique(r.a for r in rows))
isnothing(a_sel) || (as = filter(a -> any(isapprox(a; atol = 1e-8), a_sel), as))

c_exact = 7 / 10
Xof(L) = log(2L / π) / 6
set_theme!(theme_latexfonts())
fig = Figure(backgroundcolor = :white, fontsize = 22, size = (1500, 650))
Label(fig[-1, 1:2], L"Random golden chain $J \in \{1, a\}$ ($p = 1/2$), hybrid ITE"; fontsize = 24)
Label(fig[0, 1:2], tag; fontsize = 16, font = :regular)
Ls_all = sort(unique(r.L for r in rows))
ax1 = Axis(fig[1, 1]; xlabel = L"L", ylabel = L"\overline{S}(L/2)", xscale = log10, xticks = Ls_all, title = "middle-bond entropy")
ax2 = Axis(fig[1, 2]; xlabel = L"L", ylabel = L"c(L) = 6\,\Delta \overline{S}(L/2) / \Delta \ln L", xscale = log10, xticks = Ls_all,
           title = "local slope between consecutive L")

println("S̄(L/2) = (c/6) ln(2L/π) + s₀ per a (L ≥ $Lmin):")
ref = nothing
for (k, a) in enumerate(as)
    col = Makie.wong_colors()[mod1(k, 7)]
    rs = sort(filter(r -> r.a == a && r.L >= Lmin, rows); by = r -> r.L)
    isempty(rs) && continue
    Ls, S, err = [r.L for r in rs], [r.S for r in rs], [r.err for r in rs]
    conv = [r.converged for r in rs]
    errorbars!(ax1, Ls, S, err; color = col)
    scatter!(ax1, Ls[conv], S[conv]; color = col, markersize = 13, label = L"a = %$a")
    any(.!conv) && scatter!(ax1, Ls[.!conv], S[.!conv]; color = :white, strokecolor = col, strokewidth = 2, markersize = 13)
    if length(rs) >= 2
        X = Xof.(Ls)
        c, s0 = hcat(X, ones(length(X))) \ S
        Lc = range(extrema(Ls)...; length = 100)
        lines!(ax1, Lc, c .* Xof.(Lc) .+ s0; color = col)
        L_loc = sqrt.(Ls[1:end-1] .* Ls[2:end])
        c_loc = diff(S) ./ diff(X)
        c_err = sqrt.(err[1:end-1] .^ 2 .+ err[2:end] .^ 2) ./ diff(X)
        errorbars!(ax2, L_loc, c_loc, c_err; color = col)
        scatterlines!(ax2, L_loc, c_loc; color = col, markersize = 13, label = L"a = %$a,\ \mathrm{fit}\ c = %$(round(c; digits = 3))")
        @printf("  a = %.4f: c = %.4f, s₀ = %.4f (L = %s); local slopes %s\n", a, c, s0, Ls, join((@sprintf("%.3f", x) for x in c_loc), ", "))
    end
    (isnothing(ref) || a == 1.0) && (global ref = (Ls[end], S[end]))
end
if !isnothing(ref)
    Lc = range(extrema(Ls_all)...; length = 100)
    lines!(ax1, Lc, c_exact .* (Xof.(Lc) .- Xof(ref[1])) .+ ref[2]; linestyle = :dash, color = :gray, label = L"c = 7/10")
end
hlines!(ax2, [c_exact]; linestyle = :dash, color = :gray, label = L"c = 7/10")
Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, nbanks = 2)
Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, nbanks = 2)

mkpath("plots")
file = joinpath("plots", "$(MODEL)_$(tag).png")
save(file, fig)
println("saved $file")
