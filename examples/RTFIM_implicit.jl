# Random transverse-field Ising chain with implicit imaginary time steps (Groundstate_FiniteImplicitITE),
#   H_w = -Σ J_{wᵢ} Zᵢ Zᵢ₊₁ - Σ h_{wᵢ} Xᵢ,
# compared with the exact free-fermion solution of every disorder realization (DisorderKit.sample_RTFIM).
#
# Every implicit step solves, for all disorder words u at once,
#   (I + θ Δτ G(u)) x(u) = (I - (1-θ) Δτ G(u)) y(u),   G(u) = H(u) - E(u),
# with E(u) the energy of the realization (a one-site shift plus a compressed residual energy), so that every conditional
# norm is kept to first order. The step is stable for large Δτ (θ = 1/2: Crank-Nicolson), but its residual energy and
# norm filters need a reasonably normalized start: the recipe of the disorder_itebd runs is a short explicit
# (Groundstate_FiniteNormalizedITE) warm-up at a small cap, then implicit steps with Δτ = 1 at the final cap.
#
# The disorder follows the binary distribution of examples/RTFIM.jl: hᵢ ∈ e^δ {1, e^{-2W}}, Jᵢ ∈ {1, e^{-2W}}.
using TensorKit, DisorderKit, CairoMakie, TimerOutputs, Printf

# Model
δ = 0.0
W = 0.8
hs = exp(δ) * [1.0, exp(-2W)]
Js = [1.0, exp(-2W)]
ps = fill(0.25, 4)                               # P(h, J) for the pairs (h, J), h running fastest
Hs = DisorderKit.random_transverse_field_ising(Js, hs)
L = 10                                           # 2·4^(L-1) realizations: the free-fermion average below is exact

# 1. Explicit warm-up: τ = 5 at cap 8
Δτ_warm = 0.05
D_warm = 8
warmup = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = D_warm, order = 2, maxiter = 100, convtol = 0.0)
t_warm = @elapsed ψw, _, info_w = DisorderKit.groundstate(DisorderKit.plus_state(Hs, ps, L), Hs, Δτ_warm, warmup)

# 2. Implicit steps: Δτ = 1 at cap 32 (residual energy rank 16, inverse-norm filter rank 16, cross width 32)
Δτ = 1.0
D = 32
to = TimerOutput()
alg = DisorderKit.Groundstate_FiniteImplicitITE(; maxD = D, maxiter = 30, convtol = 1e-9, verbosity = 1, timer_output = to)
t_impl = @elapsed ψ, _, info = DisorderKit.groundstate(ψw, Hs, Δτ, alg)

# Exact free-fermion reference (every realization enumerated)
ff = DisorderKit.sample_RTFIM(L, Js, hs; ps, n_samples = 10^6)
E = DisorderKit.energy_density(ψ, Hs)
@printf("E/L = %.10f (warm-up, %d steps, %.0f s)  %.10f (implicit, %d steps, %.0f s)  %.10f (free fermions, exact = %s)\n",
        info_w.Es[end], length(info_w.Es), t_warm, E, length(info.Es), t_impl, ff.E, ff.exact)
@printf("|ΔE| = %.1e (warm-up)  %.1e (implicit);  norm resets: %d of %d steps;  linear solve misses: %d\n",
        abs(info_w.Es[end] - ff.E), abs(E - ff.E), count(info.reset), length(info.reset), sum(info.linear_misses))
show(to; compact = true, allocations = false)
println()

# Figure: energy error against imaginary time for both stages, the conditional norms and the ranks of the implicit stage
set_theme!(theme_latexfonts())
fig = Figure(backgroundcolor = :white, fontsize = 22, size = (1600, 560))
Label(fig[0, 1:3], L"$L=%$L$, $δ=%$δ$, $W=%$W$: explicit warm-up ($Δτ=%$Δτ_warm$, $D=%$D_warm$), then implicit ($Δτ=%$Δτ$, $D=%$D$)"; fontsize = 24)
τ_warm = Δτ_warm .* (1:length(info_w.Es))
τ_impl = τ_warm[end] .+ Δτ .* (1:length(info.Es))

ax1 = Axis(fig[1, 1]; xlabel = L"τ", ylabel = L"|E - E_\mathrm{FF}|/L", yscale = log10)
scatterlines!(ax1, τ_warm, abs.(info_w.Es .- ff.E) .+ 1e-16; markersize = 5, label = "explicit")
scatterlines!(ax1, τ_impl, abs.(info.Es .- ff.E) .+ 1e-16; markersize = 8, label = "implicit")
axislegend(ax1; position = :rt)

ax2 = Axis(fig[1, 2]; xlabel = L"\mathrm{implicit\ step}", ylabel = L"\mathrm{RMS}\ \log Z(w)", yscale = log10)
steps = 1:length(info.Es)
scatterlines!(ax2, steps, info.pre_reset_rms; markersize = 8, label = "after the linear solve")
scatterlines!(ax2, steps, info.residual_rms .+ 1e-16; markersize = 8, label = "after the step")
scatter!(ax2, steps[info.reset], info.residual_rms[info.reset] .+ 1e-16; marker = :star5, markersize = 16, color = :black, label = "norm reset")
hlines!(ax2, [alg.norm_reset_threshold]; linestyle = :dash, color = :gray, label = "reset threshold")
Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false)   # below the panel: the data fill it

ax3 = Axis(fig[1, 3]; xlabel = L"\mathrm{implicit\ step}", ylabel = L"\mathrm{bond\ dimension}")
scatterlines!(ax3, steps, maximum.(info.bond_dimensions); markersize = 8, label = L"ψ")
scatterlines!(ax3, steps, maximum.(info.energy_ranks); markersize = 8, label = L"E_\mathrm{res}")
scatterlines!(ax3, steps, maximum.(info.filter_ranks); markersize = 8, label = L"Z^{-1}\ \mathrm{filter}")
axislegend(ax3; position = :rc)

fig
