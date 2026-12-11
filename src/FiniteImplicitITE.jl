# Implicit imaginary time evolution (port of disorder_itebd's implicit_linear_step.py): the linear solve of one step
# (linear_sweeps, implicit_linear_step), the variational norm reset and the full step (implicit_step), per-word linear
# residuals, and the ground-state algorithm Groundstate_FiniteImplicitITE.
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

sector_ket(A::AbstractTensorMap, q::Int, u::Int) = basis_ket(spacetype(A), q, u, ComplexF64; like = A)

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
two_site(A::AbstractTensorMap, B::AbstractTensorMap; alloc = contraction_allocator(A)) = @plansor allocator = alloc Θ[-1 -2 -3; -4] := A[-1 -2; 1] * B[1 -3; -4]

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
energy_transfer(GL::AbstractTensorMap, A::AbstractTensorMap, e::AbstractTensorMap, B::AbstractTensorMap; alloc = contraction_allocator(A)) =
    @plansor allocator = alloc GL′[-1 -2; -3] := GL[1 2; 4] * e[1; -1] * A[4 5; -3] * conj(B[2 5; -2])
energy_transfer_right(GR::AbstractTensorMap, A::AbstractTensorMap, e::AbstractTensorMap, B::AbstractTensorMap; alloc = contraction_allocator(A)) =
    @plansor allocator = alloc GR′[-1 -2; -3] := A[-1 5; 1] * conj(B[-2 5; 2]) * GR[1 2; 3] * e[-3; 3]

energy_boundary(A::AbstractTensorMap, e::AbstractTensorMap) = ones(storage(A, ComplexF64), space(e, 1)' ⊗ space(A, 1) ← space(A, 1))
energy_boundary_right(A::AbstractTensorMap, e::AbstractTensorMap) = ones(storage(A, ComplexF64), space(A, 3)' ⊗ space(A, 3) ← space(e, 2))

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
apply_mpo2(Θ, GL, W1, W2, GR; alloc = contraction_allocator(Θ)) = @plansor allocator = alloc y[-1 -2 -3; -4] := GL[-1 1; 2] * Θ[2 3 4; 5] * W1[1 -2; 3 6] * W2[6 -3; 4 7] * GR[5 7; -4]
apply_energy2(Θ, GL, e1, e2, GR; alloc = contraction_allocator(Θ)) = @plansor allocator = alloc y[-1 -2 -3; -4] := GL[1 -1; 2] * e1[1; 3] * e2[3; 4] * Θ[2 -2 -3; 5] * GR[5 -4; 4]

apply_term(t::LocalTerm, Θ, GL, GR, i::Int, u1::Int, u2::Int) =
    t.coef * (t.mpo ? apply_mpo2(Θ, GL, t.ops[i][u1], t.ops[i+1][u2], GR) : apply_energy2(Θ, GL, t.ops[i][u1], t.ops[i+1][u2], GR))

# Σ_t t(Θ) over the terms with their frozen environments
apply_terms(terms, GLs, GRs, Θ, i, u1, u2) = sum(apply_term(t, Θ, GL, GR, i, u1, u2) for (t, GL, GR) in zip(terms, GLs, GRs))

# The same sum as a function Θ -> Σ_t t(Θ), for the many applications of one local solve. Everything that does not depend
# on Θ is done once: the energy layers and coefficients go into the environments, XL[k a'; a] = coef Σ_l GL[l a'; a] e₁[l; k] and XR[a a'; k] = Σ_r e₂[k; r] GR[a a'; r] (k the
# energy bond between the two sites, trivial sector), so an energy term is a three-tensor contraction. The terms are
# accumulated into the result of the first one (an MPO term; its coefficient, if not 1, scales that result in place:
# scaling the sparse MPO tensors instead would make them dense). Fewer temporaries per application: on a GPU each one is
# an allocation and, once dead, a finalizer at the next garbage collection
function local_operator(terms, GLs, GRs, i::Int, u1::Int, u2::Int)
    mpos = [(t.coef, GL, t.ops[i][u1], t.ops[i+1][u2], GR) for (t, GL, GR) in zip(terms, GLs, GRs) if t.mpo]
    energies = map(Iterators.filter(z -> !z[1].mpo, zip(terms, GLs, GRs))) do (t, GL, GR)
        e1, e2 = t.ops[i][u1], t.ops[i+1][u2]
        alloc = contraction_allocator(GL)
        @plansor allocator = alloc XL[-1 -2; -3] := t.coef * GL[1 -2; -3] * e1[1; -1]
        @plansor allocator = alloc XR[-1 -2; -3] := e2[-3; 1] * GR[-1 -2; 1]
        (XL, XR)
    end
    isempty(mpos) && throw(ArgumentError("local_operator needs at least one MPO term"))
    return function (Θ)
        alloc = contraction_allocator(Θ)
        c, GL, W1, W2, GR = mpos[1]
        y = apply_mpo2(Θ, GL, W1, W2, GR; alloc = alloc)
        isone(c) || LinearAlgebra.rmul!(y, c)
        for (c, GL, W1, W2, GR) in Iterators.drop(mpos, 1)
            @plansor allocator = alloc y[-1 -2 -3; -4] += c * GL[-1 1; 2] * Θ[2 3 4; 5] * W1[1 -2; 3 6] * W2[6 -3; 4 7] * GR[5 7; -4]
        end
        for (XL, XR) in energies
            @plansor allocator = alloc y[-1 -2 -3; -4] += (XL[1 -1; 2] * Θ[2 -2 -3; 5]) * XR[5 -4; 1]   # not XL * XR first (D⁴)
        end
        return y
    end
end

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
        f = local_operator(lhs, GL.lhs, GR.lhs, i, u1, u2)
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
    # K± and E are built on the CPU; the solve runs on the storage of ψ (CPU, or a GPU after Adapt.adapt(CuArray, ψ))
    like = ψ[1, 1]
    Kp = on_storage_of(like, hamiltonian_mpo(J; coefficient = θ * dτ, identity_share = 1, onsite_shift = shift.epsilon))
    Km = on_storage_of(like, hamiltonian_mpo(J; coefficient = -(1 - θ) * dτ, identity_share = 1, onsite_shift = shift.epsilon))
    E = isnothing(E) ? E : on_storage_of(like, E)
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

# Norm reset of x towards Z(u) = 1: the filter f ≈ Z^(-1/2) (retried_inverse_norm_filter, power -½, filter_kw, up to
# `retries` redraws) and the variational fit of f ⊙ x at maxD (`sweeps` sweeps). If that filter stays inadmissible, up to
# loose_passes loose resets: the best candidate without the probe tolerance (positivity and scale still required), a pass
# kept only when it lowers the RMS of log Z over the words (rms: that of x, if known); after them the strict reset once
# more, unless the RMS is already at most `threshold`, and if it is still inadmissible the state of the loose passes is
# kept. When no loose pass helps, the DomainError of the strict filter is rethrown.
# Returns (state, info of the strict filter or nothing, loose passes kept)
function norm_reset(x::FiniteDisorderMPS, words; maxD::Int, sweeps::Int = 2, threshold = nothing, rms = nothing, retries::Int = 3,
                    loose_passes::Int = 4, filter_kw = (;), rng::AbstractRNG = Random.default_rng(), to::TimerOutput = TimerOutput())
    apply(χ, F) = check_finite(unweighted_state(variational_filter_reset(weighted_tensors(χ), F; maxD = maxD, sweeps = sweeps), χ),
                               "norm reset")
    strict(χ) = @timeit to "reset_filter" retried_inverse_norm_filter(χ; filter_kw..., retries = retries, power = -0.5, rng = rng, to = to)
    F, finfo = try
        strict(x)
    catch err
        err isa DomainError || rethrow()
        φ, current, loose = x, something(rms, rms_log_norm(x, words)), 0
        @timeit to "loose_resets" for _ in 1:loose_passes
            χ = try
                Fl, = inverse_norm_filter(φ; filter_kw..., power = -0.5, probe_tol = Inf, rng = rng, to = to)
                apply(φ, Fl)
            catch e
                e isa DomainError || rethrow()
                break
            end
            r = rms_log_norm(χ, words)
            r < current || break
            φ, current, loose = χ, r, loose + 1
            !isnothing(threshold) && current <= threshold && break
        end
        loose == 0 && rethrow(err)
        !isnothing(threshold) && current <= threshold && return φ, nothing, loose
        try
            F, finfo = strict(φ)
            return (@timeit to "reset_projection" apply(φ, F)), finfo, loose
        catch e
            e isa DomainError || rethrow()
            return φ, nothing, loose                                   # keep the state of the loose passes
        end
    end
    return (@timeit to "reset_projection" apply(x, F)), finfo, 0
end

# One implicit imaginary time step of ψ (port of implicit_step):
#   1. H₁ and the residual energy E_res (normalized_shift_and_energy; energy_rank, filter_max_rank, cross_width, cross_cycles,
#      filter_tail_tol, max_phase, filter_cap, filter_retries as there);
#   2. the linear solve M₊ x = M₋ y (implicit_linear_step; dτ, θ, maxD, sweeps, krylov_tol, krylov_maxiter), on the
#      storage of ψ, or with linear_device (e.g. CuArray, with CUDA.jl loaded) on a copy of ψ adapted to it
#      (Adapt.adapt(linear_device, ψ)) and the result copied back to the CPU;
#   3. if words are given and the RMS of log Z(u) over them exceeds norm_reset_threshold, the norm reset of x (norm_reset:
#      same filter settings, filter_retries redraws, norm_reset_sweeps sweeps, and up to loose_reset_passes loose resets
#      when the reset filter stays inadmissible, e.g. after a large first step from a poorly normalized warm-up).
# The stages draw from their own random streams (seeded from rng). Returns (FiniteDisorderMPS, info) with info the
# EnergyShift, the residual energy stage infos and bond dimensions of E_res, the per-sweep linear stats, the RMS log
# norms before and after the reset (nothing without words), whether the reset ran, its filter info (nothing when the
# loose passes ended without a strict reset) and the number of loose passes kept
function implicit_step(ψ::FiniteDisorderMPS, J::FiniteJordanMPO; dτ::Real, θ::Real = 0.5, maxD::Int, sweeps::Int = 2,
                       energy_rank::Int, filter_max_rank::Int = max(energy_rank, 1), cross_width::Int = 2 * filter_max_rank,
                       cross_cycles::Int = 3, filter_tail_tol::Real = 1e-6, max_phase::Real = 0.5, filter_cap = nothing,
                       filter_retries::Int = 3, krylov_tol::Real = 1e-10, krylov_maxiter::Int = 25, words = nothing,
                       norm_reset_threshold = 0.02, norm_reset_sweeps::Int = 2, loose_reset_passes::Int = 4,
                       linear_device = nothing, rng::AbstractRNG = Random.default_rng(), to::TimerOutput = TimerOutput())
    length(ψ) >= 2 || throw(ArgumentError("the implicit step needs at least two sites"))
    isnothing(words) || !isempty(words) || throw(ArgumentError("words should be nonempty when given"))
    rng_energy, rng_filter = (Xoshiro(rand(rng, UInt64)) for _ in 1:2)
    filter_kw = (width = cross_width, cycles = cross_cycles, max_rank = filter_max_rank, tail_tol = filter_tail_tol,
                 max_phase = max_phase, cap = filter_cap)
    @timeit to "shift_and_energy" _, E, einfo = normalized_shift_and_energy(ψ, J; energy_rank = energy_rank, filter_max_rank = filter_max_rank,
                                                                            cross_width = cross_width, cross_cycles = cross_cycles,
                                                                            filter_tail_tol = filter_tail_tol, max_phase = max_phase,
                                                                            filter_cap = filter_cap, filter_retries = filter_retries,
                                                                            rng = rng_energy, to = to)
    φ, stats = @timeit to "linear_step" begin
        ψl = isnothing(linear_device) ? ψ : (@timeit to "to_device" Adapt.adapt(linear_device, ψ))
        φl, sl = implicit_linear_step(ψl, J, einfo.shift, E; dτ = dτ, θ = θ, maxD = maxD, sweeps = sweeps,
                                      krylov_tol = krylov_tol, krylov_maxiter = krylov_maxiter, to = to)
        (isnothing(linear_device) ? φl : (@timeit to "to_cpu" to_cpu(φl))), sl
    end
    check_finite(φ, "implicit linear solution")
    rms = isnothing(words) ? nothing : rms_log_norm(φ, words)
    reset = !isnothing(rms) && !isnothing(norm_reset_threshold) && rms > norm_reset_threshold
    post, finfo, loose = nothing, nothing, 0
    if reset
        φ, finfo, loose = norm_reset(φ, words; maxD, sweeps = norm_reset_sweeps, threshold = norm_reset_threshold, rms,
                                     retries = filter_retries, loose_passes = loose_reset_passes, filter_kw, rng = rng_filter, to)
        post = rms_log_norm(φ, words)
    end
    info = (shift = einfo.shift, energy = einfo, energy_ranks = isnothing(E) ? Int[] : bond_dimensions(E), linear = stats,
            rms_log_norm = rms, reset = reset, post_reset_rms_log_norm = post, reset_filter = finfo, loose_resets = loose)
    return φ, info
end

implicit_step(ψ::FiniteDisorderMPS, Hs::DisorderMPOHam; kwargs...) = implicit_step(ψ, FiniteJordanMPO(Hs, ψ.sectors); kwargs...)

#==========================================================================================
 Per-word linear residuals (diagnostic)
==========================================================================================#

# ‖M₊(u) x(u) - M₋(u) y(u)‖ / ‖M₋(u) y(u)‖ for every word u, with M₊ = K₊ - θ dτ Re E(u), M₋ = K₋ + (1-θ) dτ Re E(u) the
# Hamiltonian-type MPOs of the step (the scalar Re E(u) spread over the identity slot of every site). The amplitudes of the
# two-term sum MPS are propagated by QR (the carry v = [v₊ v₋] of the stacked left parts), so the residual is not obtained
# from a cancelling difference of squared norms. x, y unweighted states, J and shift as in implicit_linear_step
function word_linear_residuals(x::FiniteDisorderMPS, y::FiniteDisorderMPS, J::FiniteJordanMPO, shift::EnergyShift,
                               E::Union{Nothing, FiniteDisorderFilter}, words; θ::Real, dτ::Real)
    L = length(x)
    map(words) do w
        e = isnothing(E) ? 0.0 : real(scalar_value(E, w))
        Wp(i) = site_tensor(J, i, w[i]; coefficient = θ * dτ, identity = (1 - θ * dτ * e) / L, shift = shift.epsilon[i][w[i]])
        Wm(i) = site_tensor(J, i, w[i]; coefficient = -(1 - θ) * dτ, identity = (1 + (1 - θ) * dτ * e) / L, shift = shift.epsilon[i][w[i]])
        step(v, A, W) = @plansor X[-1 -2; -3 -4] := v[-1; 1 2] * A[1 3; -3] * W[2 -2; 3 -4]   # k ⊗ s ← b ⊗ j
        start(A, W) = ones(ComplexF64, oneunit(space(A, 1)) ← space(A, 1) ⊗ space(W, 1))
        vp, vm, vb = start(x[1, w[1]], Wp(1)), start(y[1, w[1]], Wm(1)), start(y[1, w[1]], Wm(1))
        lv, lb = 0.0, 0.0                                       # log scales of the residual carry and the denominator carry
        for i in 1:L-1
            Xp, Xm = step(vp, x[i, w[i]], Wp(i)), -step(vm, y[i, w[i]], Wm(i))
            Fp, Fm = domain(Xp), domain(Xm)
            ip, iq = isomorphism(fuse(Fp), Fp), isomorphism(fuse(Fm), Fm)
            Pp = catdomain(id(ComplexF64, fuse(Fp)), zeros(ComplexF64, fuse(Fp) ← fuse(Fm)))   # projections of the direct sum
            Pm = catdomain(zeros(ComplexF64, fuse(Fm) ← fuse(Fp)), id(ComplexF64, fuse(Fm)))
            _, R = left_orth(catdomain(Xp * ip', Xm * iq'))
            m = LinearAlgebra.norm(R, Inf)
            m == 0 && return 0.0
            R, lv = R / m, lv + log(m)
            vp, vm = R * Pp' * ip, R * Pm' * iq
            _, vb = left_orth(step(vb, y[i, w[i]], Wm(i)))
            mb = LinearAlgebra.norm(vb, Inf)
            vb, lb = vb / mb, lb + log(mb)
        end
        r = step(vp, x[L, w[L]], Wp(L)) + step(vm, y[L, w[L]], Wm(L))    # the last site adds the two terms (vm carries the sign)
        b = step(vb, y[L, w[L]], Wm(L))
        LinearAlgebra.norm(r) / LinearAlgebra.norm(b) * exp(lv - lb)
    end
end

#==========================================================================================
 The algorithm
==========================================================================================#

# Ground state by implicit (θ-scheme) imaginary time steps, implicit_step per step. Rank settings follow disorder_itebd's
# ImplicitEnergyPolicy relative to the bond dimension cap D_max of the step: residual energy rank round(energy_rank_ratio D_max),
# inverse-norm filter rank round(filter_rank_ratio D_max) (default the energy ratio), cross width
# round(cross_width_ratio D_max) (default twice the filter ratio); explicit values override the ratios.
# The implicit step needs a reasonably normalized start (e.g. a short explicit Groundstate_FiniteNormalizedITE run): the
# inverse-norm filters fail closed (DomainError) when Z(u) varies too much for their rank. When a step fails with a
# DomainError, groundstate warns, stops and returns the state of the last completed step (written to the checkpoint too)
# with the error message in info.stopped (nothing: no step failed)
struct Groundstate_FiniteImplicitITE <: AbstractAlgorithm
    maxD::Vector{Pair{Int, Int}}        # stage schedule (number of steps => cap D_max), the last cap is kept afterwards
    θ::Float64                          # 0.5: Crank-Nicolson, 1: backward Euler
    sweeps::Int                         # two-site sweeps of the linear solve
    energy_rank_ratio::Float64
    energy_rank::Union{Nothing, Int}    # 0: one-site shift only
    filter_rank_ratio::Union{Nothing, Float64}
    filter_max_rank::Union{Nothing, Int}
    cross_width_ratio::Union{Nothing, Float64}
    cross_width::Union{Nothing, Int}
    cross_cycles::Int
    filter_tail_tol::Float64
    max_phase::Float64
    filter_cap::Union{Nothing, Float64} # soft cap of |log Z| in the inverse-norm filters (soft_cap)
    filter_retries::Int                 # redraws of an inadmissible inverse-norm filter (retried_inverse_norm_filter)
    krylov_tol::Float64
    krylov_maxiter::Int
    norm_reset_threshold::Union{Nothing, Float64}   # RMS log Z(u) over the assessment words above which the norm is reset
                                                    # (0.005, below disorder_itebd's 0.02: the Z-weighted energy then stays unbiased)
    norm_reset_sweeps::Int
    loose_reset_passes::Int             # loose resets when the reset filter stays inadmissible (implicit_step)
    linear_device                       # where the linear solve runs (implicit_step): nothing for the CPU, or an Adapt
                                        # target such as CuArray (with CUDA.jl loaded); the rest of the step stays on the CPU
    n_assess::Int
    seed::Int
    convtol::Float64
    maxiter::Int
    verbosity::Int
    timer_output::TimerOutput
    finalizer::Finalizer
    checkpoint_file::Union{Nothing, String}   # save_state of ψ every checkpoint_every steps and at the end (nothing: none)
    checkpoint_every::Int

    function Groundstate_FiniteImplicitITE(; maxD::Union{Int, Vector{Pair{Int, Int}}} = 16, θ::Real = 0.5, sweeps::Int = 2,
                                           energy_rank_ratio::Real = 0.5, energy_rank::Union{Nothing, Int} = nothing,
                                           filter_rank_ratio::Union{Nothing, Real} = nothing, filter_max_rank::Union{Nothing, Int} = nothing,
                                           cross_width_ratio::Union{Nothing, Real} = nothing, cross_width::Union{Nothing, Int} = nothing,
                                           cross_cycles::Int = 3, filter_tail_tol::Real = 1e-6, max_phase::Real = 0.5,
                                           filter_cap::Union{Nothing, Real} = nothing, filter_retries::Int = 3, krylov_tol::Real = 1e-10,
                                           krylov_maxiter::Int = 25, norm_reset_threshold::Union{Nothing, Real} = 0.005,
                                           norm_reset_sweeps::Int = 2, loose_reset_passes::Int = 4, linear_device = nothing,
                                           n_assess::Int = 128, seed::Int = 20266002, convtol::Real = 1e-8, maxiter::Int = 100,
                                           verbosity::Int = 0, timer_output::TimerOutput = TimerOutput(),
                                           finalizer::Finalizer = Finalizer(Float64, energy_density),
                                           checkpoint_file::Union{Nothing, String} = nothing, checkpoint_every::Int = 10)
        checkpoint_every >= 1 || throw(ArgumentError("checkpoint_every should be positive"))
        filter_retries >= 0 && loose_reset_passes >= 0 || throw(ArgumentError("filter_retries and loose_reset_passes should be nonnegative"))
        schedule = maxD isa Int ? [1 => maxD] : maxD
        (!isempty(schedule) && all(s -> s.first >= 1 && s.second >= 1, schedule)) || throw(ArgumentError("invalid cap schedule"))
        0 <= θ <= 1 || throw(ArgumentError("θ should be in [0, 1]"))
        energy_rank_ratio > 0 && all(r -> isnothing(r) || r > 0, (filter_rank_ratio, cross_width_ratio)) ||
            throw(ArgumentError("rank ratios should be positive"))
        isnothing(energy_rank) || energy_rank >= 0 || throw(ArgumentError("energy_rank should be nonnegative"))
        return new(schedule, θ, sweeps, energy_rank_ratio, energy_rank, filter_rank_ratio, filter_max_rank, cross_width_ratio, cross_width,
                   cross_cycles, filter_tail_tol, max_phase, filter_cap, filter_retries, krylov_tol, krylov_maxiter,
                   norm_reset_threshold, norm_reset_sweeps, loose_reset_passes, linear_device, n_assess, seed, convtol, maxiter, verbosity, timer_output, finalizer, checkpoint_file,
                   checkpoint_every)
    end
end

function cap_at(alg::Groundstate_FiniteImplicitITE, ix::Int)
    last = 0
    for (steps, cap) in alg.maxD
        last += steps
        ix <= last && return cap
    end
    return alg.maxD[end].second
end

# (residual energy rank, inverse-norm filter rank, cross width) of a step with cap D_max
function stage_sizes(alg::Groundstate_FiniteImplicitITE, cap::Int)
    filter_ratio = something(alg.filter_rank_ratio, alg.energy_rank_ratio)
    width_ratio = something(alg.cross_width_ratio, 2 * filter_ratio)
    energy_rank = something(alg.energy_rank, max(1, round(Int, alg.energy_rank_ratio * cap)))
    filter_rank = something(alg.filter_max_rank, max(1, round(Int, filter_ratio * cap)))
    width = something(alg.cross_width, max(1, round(Int, width_ratio * cap)))
    return energy_rank, filter_rank, width
end

# Per step diagnostics of Groundstate_FiniteImplicitITE
mutable struct FiniteImplicitITEInfo
    Es::Vector{Float64}                     # energy density
    ϵsconv::Vector{Float64}                 # |ΔE|/dτ
    caps::Vector{Int}                       # cap of the step
    energy_ranks::Vector{Vector{Int}}       # bond dimensions of the residual energy (empty: shift only)
    filter_ranks::Vector{Vector{Int}}       # bond dimensions of the inverse-norm filter of the residual energy
    filter_tail_tol::Vector{Float64}        # accepted tail tolerance of that filter (NaN: shift only)
    filter_retries::Vector{Int}             # redraws that filter needed (0: none)
    linear_misses::Vector{Int}              # local solves that missed krylov_tol (all sweeps)
    linear_fallbacks::Vector{Int}           # local solves that needed the GMRES fallback
    linear_residual_max::Vector{Float64}    # largest relative local residual
    discarded_max::Vector{Float64}          # largest relative discarded weight of the splits
    bond_dimensions::Vector{Vector{Int}}    # bond dimensions of ψ
    pre_reset_rms::Vector{Float64}          # RMS of log Z(u) over the assessment words after the linear solve
    reset::Vector{Bool}                     # the norm reset ran
    loose_resets::Vector{Int}               # loose reset passes kept (the strict reset filter was inadmissible)
    residual_rms::Vector{Float64}           # RMS of log Z(u) of the new ψ over the assessment words
    residual_max::Vector{Float64}           # maximal |log Z(u)| of the new ψ over the assessment words
    stopped::Union{Nothing, String}         # why the run stopped early: the DomainError of the failed step (nothing: none)
end

FiniteImplicitITEInfo() = FiniteImplicitITEInfo(Float64[], Float64[], Int[], Vector{Int}[], Vector{Int}[], Float64[], Int[], Int[], Int[],
                                                Float64[], Float64[], Vector{Int}[], Float64[], Bool[], Int[], Float64[], Float64[], nothing)

function groundstate(ψ0::FiniteDisorderMPS, Hs::DisorderMPOHam, dτ::Float64, alg::Groundstate_FiniteImplicitITE)
    data = Vector{alg.finalizer.E}()
    info = FiniteImplicitITEInfo()
    L = length(ψ0)
    to = alg.timer_output
    J = FiniteJordanMPO(Hs, ψ0.sectors)

    ψ = ψ0
    ix = 0
    ϵ_conv = 1.0
    @timeit to "energy_density" Eprev = energy_density(ψ, Hs)
    while (ϵ_conv > alg.convtol) && (ix+1 <= alg.maxiter)
        ix += 1
        cap = cap_at(alg, ix)
        energy_rank, filter_rank, width = stage_sizes(alg, cap)
        (alg.verbosity > 0) && (@info "Iteration $ix, cap = $cap")
        rng(role) = Xoshiro(hash((alg.seed, L, ix, role)))   # independent random streams for every role and step

        words = assessment_words(ψ.ps, alg.n_assess; rng = rng(:words))
        step = try
            @timeit to "implicit_step" implicit_step(ψ, J; dτ = dτ, θ = alg.θ, maxD = cap, sweeps = alg.sweeps,
                                                     energy_rank = energy_rank, filter_max_rank = filter_rank, cross_width = width,
                                                     cross_cycles = alg.cross_cycles, filter_tail_tol = alg.filter_tail_tol,
                                                     max_phase = alg.max_phase, filter_cap = alg.filter_cap, filter_retries = alg.filter_retries,
                                                     krylov_tol = alg.krylov_tol, krylov_maxiter = alg.krylov_maxiter, words = words,
                                                     norm_reset_threshold = alg.norm_reset_threshold,
                                                     norm_reset_sweeps = alg.norm_reset_sweeps, loose_reset_passes = alg.loose_reset_passes,
                                                     linear_device = alg.linear_device, rng = rng(:step), to = to)
        catch err
            err isa DomainError || rethrow()
            info.stopped = "step $ix: " * sprint(showerror, err)
            @warn "Implicit step $ix failed, stopping with the state of step $(ix - 1)\n$(info.stopped)"
            write_checkpoint(alg.checkpoint_file, alg.checkpoint_every, ψ, ix - 1, true; E = Eprev, dτ, cap)
            break
        end
        ψ, sinfo = step
        @timeit to "assess_normalization" residuals = normalization_residuals(ψ, words)
        rms, rmax = sqrt(mean(abs2, residuals)), maximum(abs, residuals)
        stats = sinfo.linear
        (alg.verbosity > 1) && (@info(crayon"magenta"("Linear solve: misses = $(sum(s -> s.misses, stats)), residual max = $(maximum(s -> s.residual_max, stats)); norm reset = $(sinfo.reset), RMS log Z = $(rms)")))

        @timeit to "energy_density" E = energy_density(ψ, Hs)
        ϵ_conv = abs(Eprev - E)/dτ
        Eprev = E
        (alg.verbosity > 0) && (@info(crayon"light_blue"("Convergence error: (E, dE) = ($(E), $(ϵ_conv))")))

        finfo = sinfo.energy.filter
        push!(info.Es, E)
        push!(info.ϵsconv, ϵ_conv)
        push!(info.caps, cap)
        push!(info.energy_ranks, sinfo.energy_ranks)
        push!(info.filter_ranks, isnothing(finfo) ? Int[] : finfo.filter_ranks)
        push!(info.filter_tail_tol, isnothing(finfo) ? NaN : finfo.tail_tol)
        push!(info.filter_retries, isnothing(finfo) ? 0 : finfo.retries)
        push!(info.linear_misses, sum(s -> s.misses, stats))
        push!(info.linear_fallbacks, sum(s -> s.fallbacks, stats))
        push!(info.linear_residual_max, maximum(s -> s.residual_max, stats))
        push!(info.discarded_max, maximum(s -> s.discarded_max, stats))
        push!(info.bond_dimensions, bond_dimensions(ψ))
        push!(info.pre_reset_rms, sinfo.rms_log_norm)
        push!(info.reset, sinfo.reset)
        push!(info.loose_resets, sinfo.loose_resets)
        push!(info.residual_rms, rms)
        push!(info.residual_max, rmax)

        @timeit to "finalizer" push!(data, alg.finalizer.f!(ψ, Hs))
        last = ϵ_conv <= alg.convtol || ix + 1 > alg.maxiter
        @timeit to "checkpoint" write_checkpoint(alg.checkpoint_file, alg.checkpoint_every, ψ, ix, last; E, dτ, cap)
    end
    return ψ, data, info
end
