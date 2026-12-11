# Finite Hamiltonian-type MPOs of a disordered chain, and energies (prior averaged and per disorder word).
# The site tensors come from the Jordan blocks of a DisorderMPOHam (DisorderMPOHam.jl),
#   W = [1  L  D;
#        0  A  R;
#        0  0  1 ]   on the virtual space 1 ⊕ V ⊕ 1,
# with the coupling of bond (i, i+1) set by the sector of site i (outgoing_coupling, as time_evolution_MPO and energy).
# Every Hamiltonian-type operator the implicit ITE needs is linear in three parts of W, stored once per site and sector:
#   rest        the identity diagonals, L and A
#   completion  the last column without its identity: D and R (every term of H has exactly one completion entry)
#   corner      the identity in the slot of D
# so that the site tensor
#   W(c, η, ε) = rest + c (completion - ε corner) + η corner
# gives H (c = 1), the shifted H₁ = H - Σᵢ εᵢ(uᵢ) and K = η L I + c H₁ (η = identity_share / L per site) without touching
# the virtual structure. On the first site only the first row is kept, on the last site the last column (as
# MPSKit.open_boundary_conditions), so the parts are boundary projected once. All contractions are planar.
#
# Conventions: MPO tensors W[h s; t j] (h left, s output spin, t input spin, j right virtual), MPS tensors A[a s; b],
# MPO environments GL[a' h; a] (bra, MPO, ket bond) as in MPSKit.

#==========================================================================================
 The Jordan parts
==========================================================================================#

# Boundary projected Jordan parts of every site and disorder sector, parts[i][p] = (rest, completion, corner)
struct FiniteJordanMPO{T<:AbstractMPOTensor}
    rest::Vector{Vector{T}}
    completion::Vector{Vector{T}}
    corner::Vector{Vector{T}}
end

Adapt.adapt_structure(to, J::FiniteJordanMPO) =
    FiniteJordanMPO((map(o -> [Adapt.adapt(to, W) for W in o], getfield(J, f)) for f in (:rest, :completion, :corner))...)

Base.length(J::FiniteJordanMPO) = length(J.rest)

# Dense Jordan parts (rest, completion, corner) of one Hamiltonian sector
function jordan_parts(A, R, L, D)
    diagonal = TensorMap(jordan_mpo_tensor(zero(A), zero(R), zero(L), zero(D)))
    rest = TensorMap(jordan_mpo_tensor(A, zero(R), L, zero(D)))
    completion = TensorMap(jordan_mpo_tensor(zero(A), R, zero(L), D)) - diagonal
    corner = TensorMap(jordan_mpo_tensor(zero(A), zero(R), zero(L), id(ComplexF64, space(D, 1)))) - diagonal
    return rest, completion, corner
end

# Keep the first row on the first site, the last column on the last site: the first (last) basis vector of the trivial
# sector of the virtual space is the first (last) unit of 1 ⊕ V ⊕ 1
function project_boundaries(W::AbstractTensorMap, first::Bool, last::Bool)
    if first
        el = zeros(ComplexF64, oneunit(space(W, 1)) ← space(W, 1))
        dense_block(el)[1, 1] = 1
        @plansor W[-1 -2; -3 -4] := el[-1; 1] * W[1 -2; -3 -4]
    end
    if last
        er = zeros(ComplexF64, space(W, 4)' ← oneunit(space(W, 4)))
        b = dense_block(er)
        b[size(b, 1), 1] = 1
        @plansor W[-1 -2; -3 -4] := W[-1 -2; -3 1] * er[1; -4]
    end
    return W
end

# Jordan parts on an open chain with the disorder sectors of every site, sectors[i][p] the Hamiltonian sector of sector p
# on site i (as in FiniteDisorderMPS)
function FiniteJordanMPO(Hs::DisorderMPOHam, sectors::Vector{<:Vector{<:Integer}})
    H = outgoing_coupling(Hs)
    parts = [jordan_parts(H.As[s], H.Rs[s], H.Ls[s], H.Ds[s]) for s in eachindex(H.Rs)]
    L = length(sectors)
    site(k) = [[project_boundaries(parts[s][k], i == 1, i == L) for s in sectors[i]] for i in 1:L]
    return FiniteJordanMPO(site(1), site(2), site(3))
end

# Site tensor W(c, η, ε) of site i, sector p
site_tensor(J::FiniteJordanMPO, i::Int, p::Int; coefficient::Number = 1, identity::Number = 0, shift::Number = 0) =
    J.rest[i][p] + coefficient * (J.completion[i][p] - shift * J.corner[i][p]) + identity * J.corner[i][p]

# The MPO K = identity_share I + coefficient (H - Σᵢ εᵢ(uᵢ)) with εᵢ(p) = onsite_shift[i][p] (nothing: no shift)
function hamiltonian_mpo(J::FiniteJordanMPO; coefficient::Number = 1, identity_share::Number = 0, onsite_shift = nothing)
    L = length(J)
    opp = map(1:L) do i
        map(eachindex(J.rest[i])) do p
            ε = isnothing(onsite_shift) ? 0 : onsite_shift[i][p]
            site_tensor(J, i, p; coefficient = coefficient, identity = identity_share / L, shift = ε)
        end
    end
    return FiniteDisorderMPO(opp)
end

# Finite Hamiltonian MPO of Hs on the disorder sectors `sectors` (keywords as hamiltonian_mpo)
finite_hamiltonian_mpo(Hs::DisorderMPOHam, sectors::Vector{<:Vector{<:Integer}}; kwargs...) =
    hamiltonian_mpo(FiniteJordanMPO(Hs, sectors); kwargs...)

#==========================================================================================
 Prior averaged expectation value of an MPO
==========================================================================================#

# Grow the MPO environment GL[a' h; a] by one site (ket A, operator O, bra Ab)
mpo_transfer(GL::AbstractTensorMap, A::AbstractTensorMap, O::AbstractTensorMap, Ab::AbstractTensorMap = A; alloc = contraction_allocator(A)) =
    @plansor allocator = alloc GL′[-1 -2; -3] := GL[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])

# Left boundary environment of a chain whose first MPS and MPO bonds are one-dimensional
mpo_boundary(A::AbstractTensorMap, O::AbstractTensorMap) = ones(storage(A, ComplexF64), space(A, 1) ⊗ space(O, 1)' ← space(A, 1))

# Scalar of a closed environment (all bonds one-dimensional, trivial sector)
closed_value(GL::AbstractTensorMap) = only(dense_block(GL))

# Σ_w P(w) ⟨ψ_w|O_w|ψ_w⟩ / Σ_w P(w) ⟨ψ_w|ψ_w⟩ for an MPO O with the disorder sectors of ρ
function mpo_expectation(ρ::FiniteDisorderMPS, O::FiniteDisorderMPO)
    L = length(ρ)
    GL, GN = mpo_boundary(ρ[1, 1], O[1, 1]), id(ComplexF64, space(ρ[1, 1], 1))
    logGL, logGN = 0.0, 0.0
    for i in 1:L
        GL = sum(ρ.ps[i][p] * mpo_transfer(GL, A, O[i, p]) for (p, A) in enumerate(ρ[i]))
        GN = sum(ρ.ps[i][p] * (@plansor E[-2; -1] := A[1 3; -1] * conj(A[2 3; -2]) * GN[2; 1]) for (p, A) in enumerate(ρ[i]))
        mL, mN = LinearAlgebra.norm(GL, Inf), LinearAlgebra.norm(GN, Inf)
        (isfinite(mL) && isfinite(mN) && mN > 0) || throw(DomainError(mN, "unusable environment at site $i"))
        mL > 0 && (GL /= mL; logGL += log(mL))
        GN /= mN
        logGN += log(mN)
    end
    return closed_value(GL) / tr(GN) * exp(logGL - logGN)
end

#==========================================================================================
 Per disorder word: ⟨H⟩, ⟨H²⟩ and the centered variance
==========================================================================================#

# Two-MPO environment GL[a' h₁ h₂; a] (the ket passes O₂ first, then O₁): ⟨ψ|O₁ O₂|ψ⟩
mpo2_transfer(GL::AbstractTensorMap, A::AbstractTensorMap, O1::AbstractTensorMap, O2::AbstractTensorMap) =
    @plansor GL′[-1 -2 -3; -4] := GL[1 2 4; 6] * A[6 7; -4] * O2[4 5; 7 -3] * O1[2 3; 5 -2] * conj(A[1 3; -1])

# MPO tensor of site i, sector p of an MPO or of the Hamiltonian given by its Jordan parts
mpo_site(H::FiniteDisorderMPO, i::Int, p::Int) = H[i, p]
mpo_site(J::FiniteJordanMPO, i::Int, p::Int) = site_tensor(J, i, p)

# Per word: (E = ⟨H⟩/Z, E2 = ⟨H²⟩/Z, logZ) of the conditional state ψ_w, with H an MPO (or Jordan parts) with the
# disorder sectors of ψ. E2 - E² cancels catastrophically near eigenstates: use conditional_centered_variance there
function conditional_energy_moments(ψ::FiniteDisorderMPS, word::AbstractVector{Int}, H::Union{FiniteDisorderMPO, FiniteJordanMPO};
                                    second::Bool = true)
    A1, O1 = ψ[1, word[1]], mpo_site(H, 1, word[1])
    G1 = mpo_boundary(A1, O1)
    G2 = second ? ones(ComplexF64, space(A1, 1) ⊗ space(O1, 1)' ⊗ space(O1, 1)' ← space(A1, 1)) : nothing
    GN = id(ComplexF64, space(A1, 1))
    l1, l2, lN = 0.0, 0.0, 0.0
    rescale(G, l) = (m = LinearAlgebra.norm(G, Inf); (m > 0 && isfinite(m)) ? (G / m, l + log(m)) : (G, l))
    for (i, p) in enumerate(word)
        A, O = ψ[i, p], mpo_site(H, i, p)
        G1, l1 = rescale(mpo_transfer(G1, A, O), l1)
        second && ((G2, l2) = rescale(mpo2_transfer(G2, A, O, O), l2))
        @plansor GN′[-2; -1] := A[1 3; -1] * conj(A[2 3; -2]) * GN[2; 1]
        GN, lN = rescale(GN′, lN)
    end
    Z = real(tr(GN))
    E = real(closed_value(G1) / Z * exp(l1 - lN))
    E2 = second ? real(closed_value(G2) / Z * exp(l2 - lN)) : NaN
    return (E = E, E2 = E2, logZ = log(Z) + lN)
end

# ‖(H_w - E_w) ψ_w‖² / ‖ψ_w‖² with E_w = ⟨H⟩_w (or the given E), without the cancellation of ⟨H²⟩ - ⟨H⟩²: the amplitude
# of (H - E) ψ (the MPO shifted by E/L on every site, J the Jordan parts of H) is propagated with a QR per site,
# v[k; a h] → R of the QR of v A W : ℂ^k ⊗ s ← b ⊗ j, and the variance is ‖v_L‖² / Z.
# Returns (variance, E) — not divided by L
function conditional_centered_variance(ψ::FiniteDisorderMPS, word::AbstractVector{Int}, J::FiniteJordanMPO; E = nothing)
    L = length(ψ)
    isnothing(E) && (E = conditional_energy_moments(ψ, word, J; second = false).E)
    A1 = ψ[1, word[1]]
    W1 = site_tensor(J, 1, word[1]; shift = E / L)
    v = ones(ComplexF64, oneunit(space(A1, 1)) ← space(A1, 1) ⊗ space(W1, 1))
    lv = 0.0
    GN, lN = id(ComplexF64, space(A1, 1)), 0.0
    for (i, p) in enumerate(word)
        A = ψ[i, p]
        W = site_tensor(J, i, p; shift = E / L)
        @plansor X[-1 -2; -3 -4] := v[-1; 1 2] * A[1 3; -3] * W[2 -2; 3 -4]
        _, v = left_orth(X)
        m = LinearAlgebra.norm(v, Inf)
        m == 0 && return (0.0, E)
        v /= m
        lv += log(m)
        @plansor GN′[-2; -1] := A[1 3; -1] * conj(A[2 3; -2]) * GN[2; 1]
        mN = LinearAlgebra.norm(GN′, Inf)
        GN, lN = GN′ / mN, lN + log(mN)
    end
    return LinearAlgebra.norm(v)^2 / real(tr(GN)) * exp(2lv - lN), E
end

