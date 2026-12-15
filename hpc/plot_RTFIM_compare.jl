# Comparison of hpc/RTFIM_HybridITE.jl sweeps (e.g. without symmetry against Z2, CPU against GPU) over (L, W), from the
# observables files <DATA_DIR>/RTFIM_HybridITE/<tag>/L<L>/W<W>_obs.csv. Colour: W; marker and line style: sweep. Open markers:
# unconverged points. Two figures:
#   entropy       S̄(L/2) against L with the exact free-fermion average over the same disorder realizations (grey), the
#                 difference from it, and the local slope c(L) = 6 ΔS̄ / Δln L between consecutive L, with the clean chain
#                 (c = 1/2) and the infinite-randomness fixed point (c = ln(2)/2)
#   diagnostics   simulation time without compilation, median time per implicit step, peak RAM, peak GPU memory, largest bond dimension and
#                 energy error against L
#
# Usage (from the repo root; the dashboard runs it on the laptop's data):
#   julia --project=examples hpc/plot_RTFIM_compare.jl <tag> [<tag> ...]
# Environment (optional): DATA_DIR (default data), LMIN (smallest L drawn, default all)
# Output: plots/RTFIM_HybridITE_compare_entropy.png and plots/RTFIM_HybridITE_compare_diagnostics.png
using CairoMakie, Printf

const MODEL = "RTFIM_HybridITE"
isempty(ARGS) && error("usage: julia --project=examples hpc/plot_RTFIM_compare.jl <tag> [<tag> ...]")
tags = unique(ARGS)
Lmin = parse(Int, get(ENV, "LMIN", "0"))

number(d, k) = something(tryparse(Float64, get(d, k, "")), NaN)
# Every point of a sweep that has an observables file, as column => value (strings)
function read_sweep(tag)
    root = joinpath(get(ENV, "DATA_DIR", "data"), MODEL, tag)
    isdir(root) || error("no sweep $root")
    rows = Dict{String, String}[]
    for (dir, _, files) in walkdir(root), f in filter(endswith("_obs.csv"), files)
        lines = filter(!isempty, readlines(joinpath(dir, f)))
        length(lines) >= 2 || continue
        d = Dict(String(k) => String(v) for (k, v) in zip(split(lines[1], ','), split(lines[2], ',')))
        number(d, "L") >= Lmin && push!(rows, d)
    end
    return sort(rows; by = d -> number(d, "L"))
end
data = [read_sweep(tag) for tag in tags]
all(isempty, data) && error("no observables in these sweeps (gather the data first)")
Ws = sort(unique(number(d, "W") for rows in data for d in rows))
Ls = sort(unique(Int(number(d, "L")) for rows in data for d in rows))

# Short name of a sweep: symmetry, device and cap, and the whole tag if that is ambiguous
function short(tag)
    m = match(r"^L-W_(none|Z2)_(cpu|gpu)_.*_D(\d+)(?:_fc.*)?$", tag)
    return isnothing(m) ? tag : "$(m[1] == "Z2" ? "Z2" : "no symmetry"), $(uppercase(m[2])), D = $(m[3])"
end
names = short.(tags)
allunique(names) || (names = tags)

colors = length(Ws) <= 7 ? Makie.wong_colors()[1:length(Ws)] : cgrad(:viridis, length(Ws); categorical = true)[1:length(Ws)]
markers = [:circle, :rect, :utriangle, :diamond, :dtriangle, :star5, :pentagon, :hexagon]
styles = [:solid, :dash, :dot, :dashdot, :dashdotdot]
marker(k) = markers[mod1(k, length(markers))]
style(k) = styles[mod1(k, length(styles))]
set_theme!(theme_latexfonts())
Laxis(pos; kwargs...) = Axis(pos; xlabel = L"L", xscale = log10, xticks = (Ls, string.(Ls)), kwargs...)

# One curve per W and sweep of a column against L, with error bars if err is given
function curves!(ax, column; err = nothing, f = identity)
    drawn = 0
    for (k, rows) in enumerate(data), (j, W) in enumerate(Ws)
        rs = filter(d -> number(d, "W") == W && isfinite(f(number(d, column))), rows)
        ax.yscale[] === log10 && filter!(d -> f(number(d, column)) > 0, rs)
        isempty(rs) && continue
        x, y = [number(d, "L") for d in rs], [f(number(d, column)) for d in rs]
        isnothing(err) || errorbars!(ax, x, y, [number(d, err) for d in rs]; color = colors[j])
        lines!(ax, x, y; color = colors[j], linestyle = style(k))
        filled = [get(d, "converged", "") == "true" for d in rs]
        scatter!(ax, x, y; color = [c ? colors[j] : RGBf(1, 1, 1) for c in filled], strokecolor = colors[j], strokewidth = 2,
                 marker = marker(k), markersize = 13)
        drawn += length(rs)
    end
    return drawn
end
function legend!(pos, extra_elements = [], extra_labels = [])
    Legend(pos, [[PolyElement(; color = c) for c in colors],
                 [[LineElement(; color = :black, linestyle = style(k)), MarkerElement(; marker = marker(k), color = :black, markersize = 13)]
                  for k in eachindex(tags)], vcat([MarkerElement(; marker = :circle, color = :white, strokecolor = :black, strokewidth = 2, markersize = 13)], extra_elements)],
           [["W = $W" for W in Ws], names, vcat(["not converged"], extra_labels)], ["disorder", "sweep", "other"];
           orientation = :horizontal, framevisible = false, nbanks = max(2, length(tags)), tellheight = true, tellwidth = false)
end

# ---- Entropy
fig = Figure(backgroundcolor = :white, fontsize = 20, size = (1700, 720))
Label(fig[0, 1:3], "Critical RTFIM, h, J ∈ {1, exp(-2W)}: disorder-averaged entropy of the middle cut"; fontsize = 24)
ax1 = Laxis(fig[1, 1]; ylabel = L"\overline{S}(L/2)", title = "middle-cut entropy (grey: exact)")
ax2 = Laxis(fig[1, 2]; ylabel = L"\overline{S}(L/2) - \overline{S}_\mathrm{exact}(L/2)", title = "difference from the exact state")
ax3 = Laxis(fig[1, 3]; ylabel = L"c(L) = 6\,\Delta\overline{S}(L/2)/\Delta\ln L", title = "local slope between consecutive L")
# Exact curves: the first sweep that has the point
exact = Dict{Tuple{Float64, Int}, Float64}()
for rows in data, d in rows
    isfinite(number(d, "S_exact")) && get!(exact, (number(d, "W"), Int(number(d, "L"))), number(d, "S_exact"))
end
slope(x, y) = (sqrt.(x[1:end-1] .* x[2:end]), 6 .* diff(y) ./ diff(log.(x)))
for W in Ws
    x = filter(L -> haskey(exact, (W, L)), Ls)
    y = [exact[(W, L)] for L in x]
    isempty(x) || lines!(ax1, x, y; color = (:gray, 0.45), linewidth = 6)
    length(x) >= 2 && lines!(ax3, slope(x, y)...; color = (:gray, 0.45), linewidth = 6)
end
curves!(ax1, "S_mid"; err = "S_mid_err")
hlines!(ax2, [0.0]; color = :gray)
curves!(ax2, "dS"; err = "dS_err")
hlines!(ax3, [0.5]; color = :black, linestyle = :dash)
hlines!(ax3, [log(2) / 2]; color = :black, linestyle = :dot)
println("S̄(L/2) and the local slopes c(L):")
for (k, rows) in enumerate(data), (j, W) in enumerate(Ws)
    rs = filter(d -> number(d, "W") == W && isfinite(number(d, "S_mid")), rows)
    length(rs) >= 2 || continue
    x, y, e = [number(d, "L") for d in rs], [number(d, "S_mid") for d in rs], [number(d, "S_mid_err") for d in rs]
    xs, c = slope(x, y)
    errorbars!(ax3, xs, c, 6 .* sqrt.(e[1:end-1] .^ 2 .+ e[2:end] .^ 2) ./ diff(log.(x)); color = colors[j])
    scatterlines!(ax3, xs, c; color = colors[j], linestyle = style(k), marker = marker(k), markersize = 13)
    @printf("  %s, W = %.2f: S̄ = %s; c = %s\n", names[k], W, join((@sprintf("%.4f", v) for v in y), ", "), join((@sprintf("%.3f", v) for v in c), ", "))
end
legend!(fig[2, 1:3], [LineElement(; color = (:gray, 0.45), linewidth = 6), LineElement(; color = :black, linestyle = :dash),
                      LineElement(; color = :black, linestyle = :dot)],
        ["exact", "clean, c = 1/2", "infinite randomness, c = ln(2)/2"])
mkpath("plots")
out(kind) = joinpath("plots", "$(MODEL)_compare_$kind.png")
save(out("entropy"), fig)
println("saved $(out("entropy"))")

# ---- Diagnostics
fig = Figure(backgroundcolor = :white, fontsize = 20, size = (1700, 1050))
Label(fig[0, 1:3], "Critical RTFIM: cost and accuracy of the runs"; fontsize = 24)
panels = [("t_run", "run time (min)", "simulation time, without compilation", t -> t / 60, log10),
          ("t_step", "time per implicit step (s)", "median step, without compilation", identity, log10),
          ("ram_gb", "peak RAM (GiB)", "memory of the process", identity, identity),
          ("gpu_gb", "peak GPU memory (GiB)", "GPU memory pool", identity, identity),
          ("Dmax", "bond dimension", "largest bond dimension", identity, identity),
          ("dE", "|E − E_exact| / L", "energy error, same realizations", abs, log10)]
for (k, (column, ylabel, title, f, yscale)) in enumerate(panels)
    values = filter(isfinite, [f(number(d, column)) for rows in data for d in rows])
    yscale === log10 && filter!(>(0), values)
    ax = Laxis(fig[fldmod1(k, 3)...]; ylabel, title, yscale = isempty(values) ? identity : yscale)
    if ax.yscale[] === log10 && maximum(values) / minimum(values) < 1000       # 1, 2, 5, 10, … instead of fractional powers
        ticks = [m * 10.0^k for k in floor(Int, log10(minimum(values))):ceil(Int, log10(maximum(values))) for m in (1, 2, 5)]
        ax.yticks = (ticks, [@sprintf("%.3g", t) for t in ticks])
    end
    xlims!(ax, Ls[1] / 1.15, Ls[end] * 1.15)
    isempty(values) ? text!(ax, 0.5, 0.5; text = column == "gpu_gb" ? "no GPU runs" : "no data", space = :relative, align = (:center, :center), color = :gray) :
                      curves!(ax, column; f)
end
legend!(fig[3, 1:3])
save(out("diagnostics"), fig)
println("saved $(out("diagnostics"))")
