# Golden chain: Fibonacci anyons τ on an open chain of L sites with
#   H = -J Σᵢ P_I(i, i+1),
# P_I the projector of τ ⊗ τ onto the trivial fusion channel. For J > 0 the chain is critical, described by the
# tricritical Ising CFT with central charge c = 7/10 (J < 0: 3-state Potts, c = 4/5). The tensors live on
# Vect[FibonacciAnyon] graded spaces (anyonic braiding, no dense representation), so every contraction in DisorderKit is
# planar. The chain is clean here (one coupling, q = 1); DisorderKit.golden_chain(Js) with several couplings and
# probabilities ps gives random couplings.
#
# Ground states for several L with the hybrid recipe: explicit disorder-normalized imaginary time steps
# (Groundstate_FiniteNormalizedITE) up to τ = 5 at a small cap, then implicit Crank-Nicolson steps
# (Groundstate_FiniteImplicitITE) with Δτ = 1 at the final cap. Then the entanglement entropy of the middle bond against
# L. For the open chain
#   S(L/2) = (c/6) ln(2L/π) + s₀,
# with L/2 even for every L, so the parity oscillation of the open boundaries is the same for all points.
using TensorKit, MPSKit, DisorderKit, Printf, CairoMakie

# Model
J = -1.0
Hs = DisorderKit.golden_chain([J])
ps = [1.0]
P = space(Hs.Ds[1], 1)                                          # Vect[FibonacciAnyon](:τ => 1)
c_exact = 7 / 10

Ls = [12, 24, 48, 63, 96]                                        # L/2 even
V0 = Vect[FibonacciAnyon](:I => 4, :τ => 4)                     # bond space of the random start

# 1. Explicit warm-up: τ = 5 at cap 8. Bond caps count multiplets (sectors I and τ together)
Δτ_warm = 0.05
D_warm = 8
warmup = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = D_warm, order = 2, maxiter = round(Int, 5 / Δτ_warm), convtol = 0.0)

# 2. Implicit steps: Δτ = 1 at cap 32
Δτ = 1.0
D = 64
convtol = 1e-9
implicit = DisorderKit.Groundstate_FiniteImplicitITE(; maxD = D, maxiter = 100, convtol, verbosity = 4)

# Ground state of the chain of length L, and S(L/2) of its single word
function middle_entropy(L)
    ψ0 = DisorderKit.FiniteDisorderMPS(FiniteMPS(randn, ComplexF64, L, P, V0), Hs, ps)
    t_warm = @elapsed ψw, _, info_w = DisorderKit.groundstate(ψ0, Hs, Δτ_warm, warmup)
    t_impl = @elapsed ψ, _, info = DisorderKit.groundstate(ψw, Hs, Δτ, implicit)
    info.ϵsconv[end] <= convtol || @warn "L = $L: not converged after $(length(info.Es)) implicit steps (ϵ = $(info.ϵsconv[end]))"
    S = DisorderKit.conditional_entanglement_entropy(ψ, ones(Int, L))[L ÷ 2]
    @printf("L = %2d: E/L = %.10f (warm-up, %5.1f s)  %.10f (implicit, %2d steps, %5.1f s),  S(L/2) = %.6f, bonds ≤ %d\n",
            L, info_w.Es[end], t_warm, info.Es[end], length(info.Es), t_impl, S, maximum(info.bond_dimensions[end]))
    return S
end

S_mid = map(middle_entropy, Ls)

# Fit S(L/2) = (c/6) ln(2L/π) + s₀
X = log.(2 .* Ls ./ π) ./ 6
c_fit, s0 = hcat(X, ones(length(Ls))) \ S_mid
@printf("\nS(L/2) = (c/6) ln(2L/π) + s₀: c = %.4f (exact 7/10), s₀ = %.4f\n", c_fit, s0)

# Local slope between consecutive L, c(L) = 6 ΔS(L/2) / Δln L, at the geometric mean of the two lengths
L_loc = sqrt.(Ls[1:end-1] .* Ls[2:end])
c_loc = diff(S_mid) ./ diff(X)
for (l, c) in zip(L_loc, c_loc)
    @printf("  local slope at L = %5.2f: c = %.4f\n", l, c)
end

# Figure: S(L/2) against L on a logarithmic axis, with the fit and the slope c = 7/10, and the local slope against L
set_theme!(theme_latexfonts())
fig = Figure(backgroundcolor = :white, fontsize = 22, size = (1500, 600))
Label(fig[0, 1:2], L"Golden chain, $J = %$J$, open boundaries, warm-up to $τ = 5$ ($D=%$D_warm$), implicit $Δτ=%$Δτ$ ($D=%$D$)";
      fontsize = 24)
ax = Axis(fig[1, 1]; xlabel = L"L", ylabel = L"S(L/2)", xscale = log10, xticks = Ls, title = "middle-bond entropy")
scatter!(ax, Ls, S_mid; markersize = 14, label = "hybrid ITE")
Lc = range(extrema(Ls)...; length = 100)
Xc = log.(2 .* Lc ./ π) ./ 6
lines!(ax, Lc, c_fit .* Xc .+ s0; label = L"c = %$(round(c_fit; digits = 3))")
lines!(ax, Lc, c_exact .* Xc .+ (S_mid[end] - c_exact * X[end]); linestyle = :dash, color = :gray, label = L"c = 7/10")
axislegend(ax; position = :lt)

ax2 = Axis(fig[1, 2]; xlabel = L"L", ylabel = L"c(L) = 6\,\Delta S(L/2) / \Delta \ln L", xscale = log10, xticks = Ls,
           title = "local slope between consecutive L")
scatterlines!(ax2, L_loc, c_loc; markersize = 14, label = "hybrid ITE")
hlines!(ax2, [c_fit]; color = Makie.wong_colors()[2], label = L"\mathrm{fit},\ c = %$(round(c_fit; digits = 3))")
hlines!(ax2, [c_exact]; linestyle = :dash, color = :gray, label = L"c = 7/10")
axislegend(ax2; position = :rt)

# file = joinpath(@__DIR__, "..", "plots", "golden_chain.png")
# save(file, fig)
# println("\nsaved $file")
fig
