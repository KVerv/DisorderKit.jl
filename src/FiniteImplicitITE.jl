# The linear solve of one implicit imaginary time step (port of disorder_itebd's linear_step in implicit_linear_step.py).
# For every disorder word u the step solves
#   M₊(u) x(u) = M₋(u) y(u),   M₊ = I + θ dτ G,   M₋ = I - (1-θ) dτ G,   G(u) = H₁(u) - Re E_res(u)
# (H₁ and E_res from normalized_shift_and_energy, ImplicitEnergy.jl), with K± = I ± c H₁ as Hamiltonian-type MPOs:
#   M₊ = K₊ - (θ dτ/2)(E + E*),   K₊ = I + θ dτ H₁
#   M₋ = K₋ + ((1-θ) dτ/2)(E + E*),   K₋ = I - (1-θ) dτ H₁
# All words are solved at once in the prior-weighted space: the state is the disorder MPS with cores √p_u A_u, i.e. the
# vector Σ_u √P(u) |u⟩ ⊗ x(u), whose norm is Σ_u P(u) ‖x(u)‖². In this space the equation is one linear system, solved
# by two-site DMRG-like sweeps: the cores are canonical with respect to the fused (disorder ⊗ physical) index, and for
# the bond (i, i+1) the exterior environments are frozen and the two-site block Θ is solved locally.
# K±, E and E* are diagonal in the disorder labels, so the local system decouples into one ordinary two-site linear
# problem per label pair (u₁, u₂), all sharing the same (sector-summed) environments; they are solved independently
# with KrylovKit (CG for the Hermitian M₊, GMRES as fallback). The label pairs only meet in the SVD split of the fused
# block, which sets the new shared bond.
#
# Conventions: MPS tensors A[a s; b], MPO tensors W[h s; t j], energy cores e[l; r] (trivial sectors). Environments:
#   MPO     GL[a' h; a], GR[a h; a']       (as mpo_transfer / mpo_transfer_right)
#   energy  GL[l a'; a], GR[a a'; r]       (the energy line runs above the bra: it never crosses a spin leg)
# with a' the bra (x) and a the ket (x for M₊, y for the right-hand side). Fused cores carry the disorder leg x = ℂ^q
# (trivial sector) outermost: left form C[x a s; b] = Σ_u e_u ⊗ A_u, right form C[a s x; b] = Σ_u A_u ⊗ e_u, and the fused
# two-site block Θ[x₁ a s₁ s₂ x₂; b] = Σ e_{u₁} ⊗ Θ_{u₁u₂} ⊗ e_{u₂}, so the split into (x₁ a s₁) and (s₂ x₂ b) is a planar
# repartition. All contractions are planar (Trivial, U₁, SU₂ and anyonic sectors).

#==========================================================================================
 Prior-weighted cores and fused views
==========================================================================================#

const SectorCores = Vector{<:Vector{<:AbstractTensorMap}}

# Cores √p_u A_u of every site and sector
weighted_tensors(ψ::FiniteDisorderMPS) = [[sqrt(ψ.ps[i][u]) * A for (u, A) in enumerate(ψ[i])] for i in 1:length(ψ)]

# The FiniteDisorderMPS of weighted cores x (√p_u divided out again)
unweighted_state(x::SectorCores, ψ::FiniteDisorderMPS) =
    FiniteDisorderMPS([[A / sqrt(ψ.ps[i][u]) for (u, A) in enumerate(x[i])] for i in eachindex(x)], ψ.ps, ψ.sectors)

sector_ket(A::AbstractTensorMap, q::Int, u::Int) = basis_ket(spacetype(A), q, u, ComplexF64)

# Fused left form C[x a s; b] and right form C[a s x; b] of the sector cores As of one site
fuse_left(As::AbstractVector) = sum(sector_ket(A, length(As), u) ⊗ A for (u, A) in enumerate(As))
fuse_right(As::AbstractVector) = sum(A ⊗ sector_ket(A, length(As), u) for (u, A) in enumerate(As))

# The sector cores A_u[a s; b] of a fused core with q sectors
function split_left(C::AbstractTensorMap, q::Int)
    return map(1:q) do u
        e = sector_ket(C, q, u)
        @plansor A[-1 -2; -3] := conj(e[1]) * C[1 -1 -2; -3]
    end
end
function split_right(C::AbstractTensorMap, q::Int)
    return map(1:q) do u
        e = sector_ket(C, q, u)
        @plansor A[-1 -2; -3] := C[-1 -2 1; -3] * conj(e[1])
    end
end

# Right-canonical form of the fused cores of sites 2..L (an LQ per site, R absorbed to the left); the norm ends up in site 1
function right_canonicalize!(x::SectorCores)
    for i in length(x):-1:2
        R, Q = right_orth(repartition(fuse_right(x[i]), 1))       # a ← (s x b), Q with orthonormal rows
        x[i] = split_right(repartition(Q, 3), length(x[i]))
        x[i-1] = [A * R for A in x[i-1]]
    end
    return x
end

# Two-site block Θ_{u₁u₂}[a s₁ s₂; b] of two neighbouring sector cores
two_site(A::AbstractTensorMap, B::AbstractTensorMap) = @plansor Θ[-1 -2 -3; -4] := A[-1 -2; 1] * B[1 -3; -4]

# Fused block Θ[x₁ a s₁ s₂ x₂; b] of the per-pair blocks Θs[u₁, u₂]
function fuse_block(Θs::AbstractMatrix)
    q1, q2 = size(Θs)
    return sum(sector_ket(Θs[u1, u2], q1, u1) ⊗ Θs[u1, u2] ⊗ sector_ket(Θs[u1, u2], q2, u2) for u1 in 1:q1, u2 in 1:q2)
end

# Truncated SVD split of a fused block into the sector cores of sites i and i+1: rank <= maxD and singular values
# above 1e-12 s₁. center = :right keeps the left core an isometry (S moves right), :left the right core.
# Returns (left cores, right cores, kept rank, relative discarded weight)
function split_block(Θ::AbstractTensorMap, q1::Int, q2::Int, maxD::Int, center::Symbol)
    U, S, Vh, ϵ = robust_svd_trunc(repartition(Θ, 3); trunc = truncrank(maxD) & trunctol(; rtol = 1e-12, p = Inf))
    left, right = center === :right ? (U, S * Vh) : (U * S, Vh)
    return split_left(left, q1), split_right(repartition(right, 3), q2), bond_dim(domain(U)), ϵ / LinearAlgebra.norm(Θ)
end

#==========================================================================================
 Environment banks
==========================================================================================#

# Left (GL[l a'; a]) and right (GR[a a'; r]) environment of a scalar energy layer e, grown by one site (ket A, bra B)
energy_transfer(GL::AbstractTensorMap, A::AbstractTensorMap, e::AbstractTensorMap, B::AbstractTensorMap) =
    @plansor GL′[-1 -2; -3] := GL[1 2; 4] * e[1; -1] * A[4 5; -3] * conj(B[2 5; -2])
energy_transfer_right(GR::AbstractTensorMap, A::AbstractTensorMap, e::AbstractTensorMap, B::AbstractTensorMap) =
    @plansor GR′[-1 -2; -3] := A[-1 5; 1] * conj(B[-2 5; 2]) * GR[1 2; 3] * e[-3; 3]

energy_boundary(A::AbstractTensorMap, e::AbstractTensorMap) = ones(ComplexF64, space(e, 1)' ⊗ space(A, 1) ← space(A, 1))
energy_boundary_right(A::AbstractTensorMap, e::AbstractTensorMap) = ones(ComplexF64, space(A, 3)' ⊗ space(A, 3) ← space(e, 2))

# One term of the local operator: an MPO (mpo = true) or scalar energy layer ops[i][u], the ket is x or y (rhs = true),
# with coefficient coef
struct LocalTerm{T}
    mpo::Bool
    ops::Vector{Vector{T}}
    rhs::Bool
    coef::Float64
end

ket_cores(t::LocalTerm, x, y) = t.rhs ? y : x

left_boundary(t::LocalTerm, x) = t.mpo ? mpo_boundary(x[1][1], t.ops[1][1]) : energy_boundary(x[1][1], t.ops[1][1])
right_boundary(t::LocalTerm, x) = t.mpo ? mpo_boundary_right(x[end][1], t.ops[end][1]) : energy_boundary_right(x[end][1], t.ops[end][1])

# Environment of the sites < i+1 from that of the sites < i (sum over the sectors of site i; the weights are in the cores)
function grow_left(t::LocalTerm, G::AbstractTensorMap, i::Int, x, y)
    kets = ket_cores(t, x, y)
    transfer = t.mpo ? mpo_transfer : energy_transfer
    return sum(transfer(G, kets[i][u], t.ops[i][u], x[i][u]) for u in eachindex(x[i]))
end

function grow_right(t::LocalTerm, G::AbstractTensorMap, i::Int, x, y)
    kets = ket_cores(t, x, y)
    transfer = t.mpo ? mpo_transfer_right : energy_transfer_right
    return sum(transfer(G, kets[i][u], t.ops[i][u], x[i][u]) for u in eachindex(x[i]))
end

# All left environments GLs[j] (sites < j, j = 1..L) and right environments GRs[j] (sites > j)
function left_environments(t::LocalTerm, x, y)
    G = Vector{Any}(undef, length(x))
    G[1] = left_boundary(t, x)
    for j in 1:length(x)-1
        G[j+1] = grow_left(t, G[j], j, x, y)
    end
    return G
end

function right_environments(t::LocalTerm, x, y)
    G = Vector{Any}(undef, length(x))
    G[end] = right_boundary(t, x)
    for j in length(x)-1:-1:1
        G[j] = grow_right(t, G[j+1], j + 1, x, y)
    end
    return G
end

#==========================================================================================
 Local two-site problem
==========================================================================================#

# Two-site action of an MPO (W₁, W₂) and of a scalar energy layer (e₁, e₂, identity on the spins) on Θ[a s₁ s₂; b]
apply_mpo2(Θ, GL, W1, W2, GR) = @plansor y[-1 -2 -3; -4] := GL[-1 1; 2] * Θ[2 3 4; 5] * W1[1 -2; 3 6] * W2[6 -3; 4 7] * GR[5 7; -4]
apply_energy2(Θ, GL, e1, e2, GR) = @plansor y[-1 -2 -3; -4] := GL[1 -1; 2] * e1[1; 3] * e2[3; 4] * Θ[2 -2 -3; 5] * GR[5 -4; 4]

apply_term(t::LocalTerm, Θ, GL, GR, i::Int, u1::Int, u2::Int) =
    t.coef * (t.mpo ? apply_mpo2(Θ, GL, t.ops[i][u1], t.ops[i+1][u2], GR) : apply_energy2(Θ, GL, t.ops[i][u1], t.ops[i+1][u2], GR))

# Σ_t t(Θ) over the terms with their frozen environments
apply_terms(terms, GLs, GRs, Θ, i, u1, u2) = sum(apply_term(t, Θ, GL, GR, i, u1, u2) for (t, GL, GR) in zip(terms, GLs, GRs))

# Solve f(Θ) = b from the guess Θ0 with CG (f Hermitian); if CG misses the relative tolerance tol (true residual, with a
# little slack for its recurrence), GMRES restarts from the better of Θ0 and the CG iterate. A miss is reported, not thrown
function local_solve(f, b, Θ0; tol::Real, maxiter::Int)
    nb = LinearAlgebra.norm(b)
    nb == 0 && return zero(b), (converged = true, residual = 0.0, fallback = false, iterations = 0)
    residual(Θ) = (r = LinearAlgebra.norm(b - f(Θ)) / nb; isfinite(r) ? r : Inf)
    Θ, info = KrylovKit.linsolve(f, b, Θ0, KrylovKit.CG(; maxiter = maxiter, tol = tol * nb, verbosity = 0))
    r = residual(Θ)
    iterations = info.numops
    r <= 10 * tol && return Θ, (converged = true, residual = r, fallback = false, iterations = iterations)
    r0 = residual(Θ0)
    start = r0 <= r ? Θ0 : Θ
    alg = KrylovKit.GMRES(; krylovdim = min(dim(b), 100), maxiter = max(1, cld(maxiter, 25)), tol = tol * nb, verbosity = 0)
    Θ, info = KrylovKit.linsolve(f, b, start, alg)
    r = residual(Θ)
    return Θ, (converged = r <= 10 * tol, residual = r, fallback = true, iterations = iterations + info.numops)
end

# Solve the bond (i, i+1) for every label pair: M₊ Θ = M₋ Y with the environments of the terms frozen.
# Returns (Θs[u₁, u₂], solve infos)
function solve_bond(lhs, rhs, GL, GR, x, y, i::Int; tol::Real, maxiter::Int)
    pairs = vec(collect(Iterators.product(eachindex(x[i]), eachindex(x[i+1]))))
    out = sector_map(pairs) do (u1, u2)
        b = apply_terms(rhs, GL.rhs, GR.rhs, two_site(y[i][u1], y[i+1][u2]), i, u1, u2)
        f = Θ -> apply_terms(lhs, GL.lhs, GR.lhs, Θ, i, u1, u2)
        isfinite(LinearAlgebra.norm(b)) || throw(DomainError(LinearAlgebra.norm(b), "nonfinite local right-hand side"))
        local_solve(f, b, two_site(x[i][u1], x[i+1][u2]); tol = tol, maxiter = maxiter)
    end
    return reshape(first.(out), length(x[i]), length(x[i+1])), last.(out)
end

#==========================================================================================
 The sweeps
==========================================================================================#

# Scalar energy cores e[i][u] of E_res (the log scale spread over the sites) and their complex conjugates
function energy_layers(E::FiniteDisorderFilter)
    factor = exp(E.log_scale / length(E))
    e = [[factor * f for f in E[i]] for i in 1:length(E)]
    conjugate(t) = (c = copy(t); dense_block(c) .= conj.(dense_block(t)); c)
    return e, [conjugate.(ei) for ei in e]
end

# The terms of M₊ (lhs, ket x) and M₋ (rhs, ket y)
function local_terms(Kp::FiniteDisorderMPO, Km::FiniteDisorderMPO, E, θ::Real, dτ::Real)
    lhs = LocalTerm[LocalTerm(true, Kp.opp, false, 1.0)]
    rhs = LocalTerm[LocalTerm(true, Km.opp, true, 1.0)]
    if !isnothing(E)
        e, ē = energy_layers(E)
        append!(lhs, [LocalTerm(false, e, false, -θ * dτ / 2), LocalTerm(false, ē, false, -θ * dτ / 2)])
        append!(rhs, [LocalTerm(false, e, true, (1 - θ) * dτ / 2), LocalTerm(false, ē, true, (1 - θ) * dτ / 2)])
    end
    return lhs, rhs
end

# Two-site sweeps (left to right, then right to left) solving M₊ x = M₋ y for the weighted cores y (not modified), starting
# from x = y. Returns (x, stats), one NamedTuple per sweep: solves, CG fallbacks, misses, largest relative residual,
# Krylov operator applications, largest kept rank and largest relative discarded weight of the splits
function linear_sweeps(y::SectorCores, Kp::FiniteDisorderMPO, Km::FiniteDisorderMPO, E; θ::Real, dτ::Real, maxD::Int,
                       sweeps::Int, tol::Real, maxiter::Int, to::TimerOutput = TimerOutput())
    L = length(y)
    L >= 2 || throw(ArgumentError("the implicit step needs at least two sites"))
    lhs, rhs = local_terms(Kp, Km, E, θ, dτ)
    x = right_canonicalize!([copy(yi) for yi in y])
    stats = NamedTuple[]
    for _ in 1:sweeps
        s = (solves = 0, fallbacks = 0, misses = 0, residual_max = 0.0, iterations = 0, keep_max = 0, discarded_max = 0.0)
        function record(infos, keep, discarded)
            s = (solves = s.solves + length(infos), fallbacks = s.fallbacks + count(v -> v.fallback, infos),
                 misses = s.misses + count(v -> !v.converged, infos),
                 residual_max = max(s.residual_max, maximum(v -> v.residual, infos)),
                 iterations = s.iterations + sum(v -> v.iterations, infos), keep_max = max(s.keep_max, keep),
                 discarded_max = max(s.discarded_max, discarded))
        end
        # left to right: right environments of the current x, left ones grown behind the centre
        @timeit to "environments" GR = (lhs = [right_environments(t, x, y) for t in lhs], rhs = [right_environments(t, x, y) for t in rhs])
        GL = (lhs = [left_boundary(t, x) for t in lhs], rhs = [left_boundary(t, x) for t in rhs])
        for i in 1:L-1
            @timeit to "solve" Θs, infos = solve_bond(lhs, rhs, GL, (lhs = [G[i+1] for G in GR.lhs], rhs = [G[i+1] for G in GR.rhs]),
                                                       x, y, i; tol = tol, maxiter = maxiter)
            @timeit to "split" x[i], x[i+1], keep, discarded = split_block(fuse_block(Θs), length(x[i]), length(x[i+1]), maxD, :right)
            record(infos, keep, discarded)
            @timeit to "environments" GL = (lhs = [grow_left(t, G, i, x, y) for (t, G) in zip(lhs, GL.lhs)],
                                            rhs = [grow_left(t, G, i, x, y) for (t, G) in zip(rhs, GL.rhs)])
        end
        # right to left
        @timeit to "environments" GL = (lhs = [left_environments(t, x, y) for t in lhs], rhs = [left_environments(t, x, y) for t in rhs])
        GR = (lhs = [right_boundary(t, x) for t in lhs], rhs = [right_boundary(t, x) for t in rhs])
        for i in L-1:-1:1
            @timeit to "solve" Θs, infos = solve_bond(lhs, rhs, (lhs = [G[i] for G in GL.lhs], rhs = [G[i] for G in GL.rhs]), GR,
                                                       x, y, i; tol = tol, maxiter = maxiter)
            @timeit to "split" x[i], x[i+1], keep, discarded = split_block(fuse_block(Θs), length(x[i]), length(x[i+1]), maxD, :left)
            record(infos, keep, discarded)
            @timeit to "environments" GR = (lhs = [grow_right(t, G, i + 1, x, y) for (t, G) in zip(lhs, GR.lhs)],
                                            rhs = [grow_right(t, G, i + 1, x, y) for (t, G) in zip(rhs, GR.rhs)])
        end
        push!(stats, s)
    end
    return x, stats
end

# One implicit linear solve of ψ: K± from the Jordan parts J with the one-site shift εᵢ (shift = EnergyShift of
# energy_shift / normalized_shift_and_energy), the residual energy E (nothing: shift only), step dτ and θ (0.5: Crank-Nicolson,
# 1: backward Euler), bond dimension maxD of the solution. Returns (FiniteDisorderMPS, per-sweep stats); the conditional
# norms are not reset (that is the norm reset of the full step)
function implicit_linear_step(ψ::FiniteDisorderMPS, J::FiniteJordanMPO, shift::EnergyShift, E::Union{Nothing, FiniteDisorderFilter};
                              dτ::Real, θ::Real = 0.5, maxD::Int, sweeps::Int = 2, krylov_tol::Real = 1e-10,
                              krylov_maxiter::Int = 25, to::TimerOutput = TimerOutput())
    0 <= θ <= 1 || throw(ArgumentError("θ should be in [0, 1]"))
    any(p -> any(<=(0), p), ψ.ps) && throw(ArgumentError("the implicit step requires strictly positive disorder probabilities"))
    Kp = hamiltonian_mpo(J; coefficient = θ * dτ, identity_share = 1, onsite_shift = shift.epsilon)
    Km = hamiltonian_mpo(J; coefficient = -(1 - θ) * dτ, identity_share = 1, onsite_shift = shift.epsilon)
    x, stats = linear_sweeps(weighted_tensors(ψ), Kp, Km, E; θ = θ, dτ = dτ, maxD = maxD, sweeps = sweeps, tol = krylov_tol,
                             maxiter = krylov_maxiter, to = to)
    return unweighted_state(x, ψ), stats
end

#==========================================================================================
 Variational norm reset and the full step
==========================================================================================#

# Best approximation z of f ⊙ x with bond dimension maxD in the prior-weighted norm (port of variational_filter_reset):
# two-site sweeps in mixed canonical form, where the exact local optimum is the projection of f ⊙ x onto the frozen
# environments (bra z, ket x, the filter f as a scalar layer), split by a truncated SVD. x are weighted cores, F an
# unweighted filter (e.g. Z^(-1/2) of x). Returns the weighted cores z
function variational_filter_reset(x::SectorCores, F::FiniteDisorderFilter; maxD::Int, sweeps::Int = 2)
    L = length(x)
    f, _ = energy_layers(F)                       # the filter cores with its scale spread over the sites
    t = LocalTerm(false, f, true, 1.0)            # bra z (the "x" of the term), ket x (its "y")
    z = right_canonicalize!([copy(xi) for xi in x])
    target(GL, GR, i) = [apply_energy2(two_site(x[i][u1], x[i+1][u2]), GL, f[i][u1], f[i+1][u2], GR)
                         for u1 in eachindex(x[i]), u2 in eachindex(x[i+1])]
    for _ in 1:sweeps
        GR, GL = right_environments(t, z, x), left_boundary(t, z)
        for i in 1:L-1
            z[i], z[i+1], = split_block(fuse_block(target(GL, GR[i+1], i)), length(x[i]), length(x[i+1]), maxD, :right)
            GL = grow_left(t, GL, i, z, x)
        end
        GL, GR = left_environments(t, z, x), right_boundary(t, z)
        for i in L-1:-1:1
            z[i], z[i+1], = split_block(fuse_block(target(GL[i], GR, i)), length(x[i]), length(x[i+1]), maxD, :left)
            GR = grow_right(t, GR, i + 1, z, x)
        end
    end
    return z
end

# Every tensor of ψ finite (fail closed otherwise)
function check_finite(ψ::FiniteDisorderMPS, what)
    all(i -> all(A -> isfinite(LinearAlgebra.norm(A)), ψ[i]), 1:length(ψ)) || throw(DomainError(what, "nonfinite $what"))
    return ψ
end

# RMS of log Z(u) over the words (0 for a sector-normalized state)
rms_log_norm(ψ::FiniteDisorderMPS, words) = sqrt(sum(abs2, normalization_residuals(ψ, words)) / length(words))

# One implicit imaginary time step of ψ (port of implicit_step):
#   1. H₁ and the residual energy E_res (normalized_shift_and_energy; energy_rank, filter_max_rank, cross_width, cross_cycles,
#      filter_tail_tol, max_phase, filter_cap as there);
#   2. the linear solve M₊ x = M₋ y (implicit_linear_step; dτ, θ, maxD, sweeps, krylov_tol, krylov_maxiter);
#   3. if words are given and the RMS of log Z(u) over them exceeds norm_reset_threshold, the norm reset: the filter
#      Z^(-1/2) of x (inverse_norm_filter, power -½, same filter settings) and the variational fit of f ⊙ x at maxD
#      (norm_reset_sweeps sweeps).
# The stages draw from their own random streams (seeded from rng). Returns (FiniteDisorderMPS, info) with info the
# EnergyShift, the residual energy stage infos, the per-sweep linear stats, the RMS log norms before and after the reset
# (nothing without words), whether the reset ran and its filter info
function implicit_step(ψ::FiniteDisorderMPS, J::FiniteJordanMPO; dτ::Real, θ::Real = 0.5, maxD::Int, sweeps::Int = 2,
                       energy_rank::Int, filter_max_rank::Int = max(energy_rank, 1), cross_width::Int = 2 * filter_max_rank,
                       cross_cycles::Int = 3, filter_tail_tol::Real = 1e-6, max_phase::Real = 0.5, filter_cap = nothing,
                       krylov_tol::Real = 1e-10, krylov_maxiter::Int = 25, words = nothing, norm_reset_threshold = 0.02,
                       norm_reset_sweeps::Int = 2, rng::AbstractRNG = Random.default_rng(), to::TimerOutput = TimerOutput())
    length(ψ) >= 2 || throw(ArgumentError("the implicit step needs at least two sites"))
    isnothing(words) || !isempty(words) || throw(ArgumentError("words should be nonempty when given"))
    rng_energy, rng_filter = (Xoshiro(rand(rng, UInt64)) for _ in 1:2)
    filter_kw = (width = cross_width, cycles = cross_cycles, max_rank = filter_max_rank, tail_tol = filter_tail_tol,
                 max_phase = max_phase, cap = filter_cap)
    @timeit to "shift_and_energy" _, E, einfo = normalized_shift_and_energy(ψ, J; energy_rank = energy_rank, filter_max_rank = filter_max_rank,
                                                                            cross_width = cross_width, cross_cycles = cross_cycles,
                                                                            filter_tail_tol = filter_tail_tol, max_phase = max_phase,
                                                                            filter_cap = filter_cap, rng = rng_energy, to = to)
    @timeit to "linear_step" φ, stats = implicit_linear_step(ψ, J, einfo.shift, E; dτ = dτ, θ = θ, maxD = maxD, sweeps = sweeps,
                                                              krylov_tol = krylov_tol, krylov_maxiter = krylov_maxiter, to = to)
    check_finite(φ, "implicit linear solution")
    rms = isnothing(words) ? nothing : rms_log_norm(φ, words)
    reset = !isnothing(rms) && !isnothing(norm_reset_threshold) && rms > norm_reset_threshold
    post, finfo = nothing, nothing
    if reset
        @timeit to "reset_filter" F, finfo = inverse_norm_filter(φ; power = -0.5, filter_kw..., rng = rng_filter, to = to)
        @timeit to "reset_projection" z = variational_filter_reset(weighted_tensors(φ), F; maxD = maxD, sweeps = norm_reset_sweeps)
        φ = check_finite(unweighted_state(z, φ), "norm reset")
        post = rms_log_norm(φ, words)
    end
    info = (shift = einfo.shift, energy = einfo, linear = stats, rms_log_norm = rms, reset = reset, post_reset_rms_log_norm = post,
            reset_filter = finfo)
    return φ, info
end

implicit_step(ψ::FiniteDisorderMPS, Hs::DisorderMPOHam; kwargs...) = implicit_step(ψ, FiniteJordanMPO(Hs, ψ.sectors); kwargs...)
