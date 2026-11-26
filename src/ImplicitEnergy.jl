# Energy pieces of the implicit imaginary time step (port of disorder_itebd's implicit_energy_shift.py and the norm
# marginals of implicit_linear_step.py). The implicit step solves, for every disorder word u,
#   (I + θ dτ G(u)) x(u) = (I - (1-θ) dτ G(u)) y(u),   G(u) = H₁(u) - Re E_res(u),
# with H₁ = H - s(u) a cheap additive shift and E_res(u) ≈ ⟨H₁⟩_u a compressed residual energy, so that G(u) ≈ H(u) - E(u)
# and every sector norm is preserved to first order. This file holds the one-site Hoeffding shift s(u) = Σᵢ εᵢ(uᵢ):
#   N̄ = Σ_u P(u) ⟨y_u|H_u|y_u⟩,         n̄ = Σ_u P(u) ⟨y_u|y_u⟩
#   μᵢᴺ(u) = Σ_{u_{-i}} P(u_{-i}) ⟨y_u|H_u|y_u⟩,   μᵢⁿ(u) likewise with the norm (site i fixed to u, no prior factor on it)
#   εᵢ(u) = Re(μᵢᴺ(u)/μᵢⁿ(u) - (L-1)/L N̄/n̄)
# For a sector-normalized state (Z(u) = 1) the shifted energy ⟨H₁⟩_u = E(u) - s(u) has zero prior mean and zero one-site
# conditional means: s is the best additive (one-site) approximation of the energy function u ↦ E(u).
# H₁ only changes the on-site slot D of the MPO (hamiltonian_mpo with onsite_shift), so its bond dimension is unchanged.

#==========================================================================================
 One-site marginals of ⟨y|O|y⟩ by a forward and a backward sweep
==========================================================================================#

# Right MPO environment GR[a h; a'] (ket, MPO, bra bond), grown by one site
mpo_transfer_right(GR::AbstractTensorMap, A::AbstractTensorMap, O::AbstractTensorMap) =
    @plansor GR′[-1 -2; -3] := A[-1 2; 1] * O[-2 3; 2 4] * conj(A[-3 3; 5]) * GR[1 4; 5]

# Right boundary environment of a chain whose last MPS and MPO bonds are one-dimensional
mpo_boundary_right(A::AbstractTensorMap, O::AbstractTensorMap) =
    ones(ComplexF64, space(A, 3)' ⊗ space(O, 4)' ← space(A, 3)')

# The local value GL · (A, O, Ā) · GR of one site
local_value(GL::AbstractTensorMap, A::AbstractTensorMap, O::AbstractTensorMap, GR::AbstractTensorMap) =
    @plansor GL[1 2; 4] * A[4 5; 6] * O[2 3; 5 7] * conj(A[1 3; 8]) * GR[6 7; 8]

# Divide by the largest entry, return (environment, accumulated log)
function rescaled(G::AbstractTensorMap, logG::Float64, what)
    m = LinearAlgebra.norm(G, Inf)
    (isfinite(m) && m > 0) || throw(DomainError(m, "unusable $what environment"))
    return G / m, logG + log(m)
end

# Prior mean and one-site marginals of ⟨y_u|O_u|y_u⟩, in log-magnitude form: returns (mean, logmean, μ, logμ) with the true
# values mean exp(logmean) and μ[i][p] exp(logμ[i][p]) (p the disorder sector of site i).
# A forward sweep stores the prior-averaged left environments, a backward sweep the right ones; the fixed site carries no prior
function one_site_marginals(ψ::FiniteDisorderMPS, O::FiniteDisorderMPO)
    L = length(ψ)
    left = Vector{Any}(undef, L + 1)
    logs = zeros(L + 1)
    left[1] = mpo_boundary(ψ[1, 1], O[1, 1])
    for i in 1:L
        G = sum(ψ.ps[i][p] * mpo_transfer(left[i], A, O[i, p]) for (p, A) in enumerate(ψ[i]))
        left[i+1], logs[i+1] = rescaled(G, logs[i], "left marginal")
    end
    mean, logmean = closed_value(left[L+1]), logs[L+1]
    μ = [zeros(ComplexF64, length(p)) for p in ψ.ps]
    logμ = [zeros(length(p)) for p in ψ.ps]
    GR, logR = mpo_boundary_right(ψ[L, 1], O[L, 1]), 0.0
    for i in L:-1:1
        for (p, A) in enumerate(ψ[i])
            μ[i][p] = local_value(left[i], A, O[i, p], GR)
            logμ[i][p] = logs[i] + logR
        end
        G = sum(ψ.ps[i][p] * mpo_transfer_right(GR, A, O[i, p]) for (p, A) in enumerate(ψ[i]))
        GR, logR = rescaled(G, logR, "right marginal")
    end
    return mean, logmean, μ, logμ
end

# Identity MPO with the disorder sectors of ψ (one-dimensional virtual bonds)
identity_mpo(ψ::FiniteDisorderMPS) = FiniteDisorderMPO(identity_layers(ψ))

#==========================================================================================
 The shift
==========================================================================================#

# One-site additive energy shift: mean = N̄/n̄, conditional[i][p] = μᵢᴺ/μᵢⁿ, epsilon[i][p] = εᵢ(p)
struct EnergyShift
    mean::ComplexF64
    conditional::Vector{Vector{ComplexF64}}
    epsilon::Vector{Vector{Float64}}
end

# s(word) = Σᵢ εᵢ(wordᵢ)
shift_value(s::EnergyShift, word::AbstractVector{Int}) = sum(s.epsilon[i][p] for (i, p) in enumerate(word))

# Norm marginals must be real and positive (fail closed otherwise)
function check_norm_marginal(v::Number, what)
    (isfinite(v) && real(v) > 0 && abs(imag(v)) <= 1e-10 * real(v)) ||
        throw(DomainError(v, "norm marginal $what must be positive Hermitian"))
    return v
end

# One-site Hoeffding shift of the energy of ψ for the Hamiltonian given by its Jordan parts J (with the disorder sectors
# of ψ). Returns (EnergyShift, H₁) with H₁ = H - Σᵢ εᵢ(uᵢ) as a FiniteDisorderMPO
function energy_shift(ψ::FiniteDisorderMPS, J::FiniteJordanMPO; to::TimerOutput = TimerOutput())
    L = length(ψ)
    @timeit to "energy_marginals" N, logN, μN, logμN = one_site_marginals(ψ, hamiltonian_mpo(J))
    @timeit to "norm_marginals" n, logn, μn, logμn = one_site_marginals(ψ, identity_mpo(ψ))
    check_norm_marginal(n, "mean")
    mean = N / n * exp(logN - logn)
    conditional = map(1:L) do i
        map(eachindex(μN[i])) do p
            check_norm_marginal(μn[i][p], "of site $i, sector $p")
            μN[i][p] / μn[i][p] * exp(logμN[i][p] - logμn[i][p])
        end
    end
    all(v -> all(isfinite, v), conditional) && isfinite(mean) || throw(DomainError(mean, "nonfinite energy marginals"))
    epsilon = [real.(c .- (L - 1) / L * mean) for c in conditional]
    return EnergyShift(mean, conditional, epsilon), hamiltonian_mpo(J; onsite_shift = epsilon)
end

energy_shift(ψ::FiniteDisorderMPS, Hs::DisorderMPOHam; kwargs...) = energy_shift(ψ, FiniteJordanMPO(Hs, ψ.sectors); kwargs...)
