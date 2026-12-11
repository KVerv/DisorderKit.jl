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
# The residual energy E_res = R ⊙ Z⁻¹ needs the inverse-norm filter Z(u)^power (inverse_norm_filter, last section): a
# direct per-word cross, real rounding in the L²(P) gauge and an admissibility check on probe words.

#==========================================================================================
 One-site marginals of ⟨y|O|y⟩ by a forward and a backward sweep
==========================================================================================#

# Right MPO environment GR[a h; a'] (ket, MPO, bra bond), grown by one site (ket A, operator O, bra Ab)
mpo_transfer_right(GR::AbstractTensorMap, A::AbstractTensorMap, O::AbstractTensorMap, Ab::AbstractTensorMap = A; alloc = contraction_allocator(A)) =
    @plansor allocator = alloc GR′[-1 -2; -3] := A[-1 2; 1] * O[-2 3; 2 4] * conj(Ab[-3 3; 5]) * GR[1 4; 5]

# Right boundary environment of a chain whose last MPS and MPO bonds are one-dimensional
mpo_boundary_right(A::AbstractTensorMap, O::AbstractTensorMap) =
    ones(storage(A, ComplexF64), space(A, 3)' ⊗ space(O, 4)' ← space(A, 3)')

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

#==========================================================================================
 Inverse-norm filter Z(u)^power with probe admissibility
==========================================================================================#

# Real scalar tensor trains as dense cores c[a, u, b] (the filters live on trivial sectors, so dense arrays are exact for
# every sector type). In the L²(P) gauge the cores carry √p_u, so that the Frobenius norm of the train is ‖f‖_{L²(P)}.

# Dense cores √p_u Re F[i][u] of a filter (the cross targets are real, so the filter is real up to rounding)
function weighted_real_cores(F::FiniteDisorderFilter, ps::Vector{<:Vector{<:Real}})
    map(1:length(F)) do i
        Ms = [real(Matrix(dense_block(f))) for f in F[i]]
        c = zeros(size(Ms[1], 1), length(Ms), size(Ms[1], 2))
        for (u, M) in enumerate(Ms)
            c[:, u, :] .= sqrt(ps[i][u]) .* M
        end
        c
    end
end

# Left-orthonormalize the train exp(logc) c₁ ⋯ c_L in place by QR, the last core normalized. Returns the log of its
# Frobenius norm (-Inf if it vanishes)
function left_orthonormalize!(c::Vector{Array{Float64, 3}}, logc::Float64)
    for i in 1:length(c)-1
        m, q, n = size(c[i])
        F = qr(reshape(c[i], m * q, n))
        Q, R = Matrix(F.Q), F.R
        peak = maximum(abs, R)
        isfinite(peak) || throw(DomainError(peak, "nonfinite real tensor train"))
        peak == 0 && return -Inf
        c[i] = reshape(Q, m, q, size(Q, 2))
        m′, q′, n′ = size(c[i+1])
        c[i+1] = reshape((R ./ peak) * reshape(c[i+1], m′, q′ * n′), size(R, 1), q′, n′)
        logc += log(peak)
    end
    tail = LinearAlgebra.norm(c[end])
    isfinite(tail) || throw(DomainError(tail, "nonfinite real tensor train"))
    tail == 0 && return -Inf
    c[end] ./= tail
    return logc + log(tail)
end

# Round the train exp(logc) c₁ ⋯ c_L to bond dimension at most cap (and its numerical support s > 1e-13 s₁) by a
# right-to-left SVD sweep of the left-orthonormal form, optimal in the Frobenius norm of the cores (the L²(P) norm for
# weighted cores). Returns (log norm of the rounded train, relative rounding error); c₁ carries the unit norm
function round_real_train!(c::Vector{Array{Float64, 3}}, logc::Float64; cap::Int)
    logc = left_orthonormalize!(c, logc)
    isfinite(logc) || throw(DomainError(logc, "real tensor train has zero or nonfinite norm"))
    discarded = 0.0
    for i in length(c):-1:2
        m, q, n = size(c[i])
        U, s, V = svd(reshape(c[i], m, q * n))
        keep = min(cap, max(1, count(>(1e-13 * s[1]), s)))
        discarded += sum(abs2, s[keep+1:end])
        c[i] = reshape(V[:, 1:keep]', keep, q, n)
        m′, q′, _ = size(c[i-1])
        c[i-1] = reshape(reshape(c[i-1], m′ * q′, m) * (U[:, 1:keep] .* s[1:keep]'), m′, q′, keep)
    end
    peak = LinearAlgebra.norm(c[1])
    (isfinite(peak) && peak > 0) || throw(DomainError(peak, "real tensor train rounding has zero or nonfinite norm"))
    c[1] ./= peak
    return logc + log(peak), sqrt(discarded)
end

# Filter from weighted cores: divide out √p_u, every site rescaled to max |entry| 1
function unweighted_filter(c::Vector{Array{Float64, 3}}, logc::Float64, ps, S::Type{<:ElementarySpace})
    opp = map(enumerate(c)) do (i, ci)
        m = maximum(abs, ci ./ reshape(sqrt.(ps[i]), 1, :, 1))
        (isfinite(m) && m > 0) || throw(DomainError(m, "unusable filter core at site $i"))
        logc += log(m)
        [complex(trivial_tensor(ci[:, u, :] ./ (m * sqrt(ps[i][u])), S, (size(ci, 1),), (size(ci, 3),))) for u in eachindex(ps[i])]
    end
    return FiniteDisorderFilter(opp, logc)
end

# Filter f(u) ≈ Z(u)^power of ψ itself (power = -1: the inverse norm of the residual energy, -½: the norm reset), from a
# direct per-word cross of width `width`, as in disorder_itebd's implicit normalization_filter:
#   1. the cross must be admissible: no queried Z(u) with negative real part or |arg Z| > π/2, max |arg Z| <= max_phase;
#   2. for every relative tail tolerance of the ladder (tail_tol, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2) the cross is
#      reconstructed (rank <= width) and rounded to max_rank in the L²(P) gauge (real part);
#   3. a candidate is admissible when on nprobes words from the prior every f(u) is real positive, the log residuals
#      (log f(u) - target(u)) / |power| are at most probe_tol and its log L²(P) norm is within scale_tol of the mean
#      probe target; the admissible candidate with the smallest RMS probe residual is returned.
# cap (nothing: none) soft-caps the targets, power·log Z → |power| cap tanh(log Z / cap) (soft_cap); the probes are
# checked against the capped target. Throws a DomainError when the cross or every candidate is inadmissible.
# Returns (FiniteDisorderFilter, info)
function inverse_norm_filter(ψ::FiniteDisorderMPS; power::Real = -1.0, width::Int = 64, cycles::Int = 3, max_rank::Int = 32,
                             tail_tol::Real = 1e-6, max_phase::Real = 0.5, cap = nothing, nprobes::Int = 64, probe_tol::Real = 0.25,
                             scale_tol::Real = 5.0, rng::AbstractRNG = Random.default_rng(), to::TimerOutput = TimerOutput())
    (isfinite(power) && power < 0) || throw(ArgumentError("power should be finite and negative"))
    (isfinite(tail_tol) && tail_tol >= 0) || throw(ArgumentError("invalid tail tolerance"))
    any(p -> any(<=(0), p), ψ.ps) && throw(ArgumentError("the inverse-norm filter requires strictly positive disorder probabilities"))
    α = -power
    ev = DirectEvaluator(ψ)
    @timeit to "collect_nested_cross" H, K, diag, S = collect_nested_cross(ev; width = width, cycles = cycles, power = power, cap = cap,
                                                                           rng = rng, to = to)
    (diag.negative_real == 0 && diag.large_phase == 0 && diag.max_phase <= max_phase) ||
        throw(DomainError(diag.max_phase, "inverse-norm cross inadmissible: $(diag.negative_real) negative real, " *
                                          "$(diag.large_phase) large phase entries"))

    words = assessment_words(ψ.ps, nprobes; rng = rng)
    @timeit to "probes" target = power .* normalization_residuals(ψ, words)          # power log Z(u)
    isnothing(cap) || (target = soft_cap.(target, α * cap))
    mean_target = sum(target) / length(target)

    ladder = tail_tol == 0 ? [0.0] : unique([tail_tol, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    best = nothing
    rejected = String[]                                          # why each candidate failed, for the error message
    @timeit to "candidates" for tol in ladder
        candidate = try
            F0, = reconstruct_filter(H, K; max_rank = width, tail_tol = tol, S = S, to = to)
            c = weighted_real_cores(F0, ψ.ps)
            l2, rounding = round_real_train!(c, F0.log_scale; cap = max_rank)
            F = unweighted_filter(c, l2, ψ.ps, S)
            values = [filter_log_value(F, w) for w in words]
            residual = (last.(values) .- target) ./ α
            nonpositive = count(v -> !(real(first(v)) > 0), values)
            finite = all(isfinite, residual)
            rmax = finite ? maximum(abs, residual) : Inf
            gap = abs(l2 - mean_target)
            ok = nonpositive == 0 && finite && gap <= scale_tol && rmax <= probe_tol
            ok || push!(rejected, "tol $tol: $nonpositive/$(length(words)) nonpositive, max residual " *
                                  "$(round(rmax; sigdigits = 3)) (≤ $probe_tol), scale gap $(round(gap; sigdigits = 3)) (≤ $scale_tol)")
            ok ? (rms = sqrt(sum(abs2, residual) / length(residual)), F = F, tol = tol, max = rmax, scale_gap = gap,
                  rounding = rounding) : nothing
        catch err
            err isa DomainError || rethrow()
            push!(rejected, "tol $tol: $(err.msg)")
            nothing
        end
        isnothing(candidate) || (isnothing(best) || candidate.rms < best.rms) && (best = candidate)
    end
    if isnothing(best)
        spread = extrema(target) ./ α
        throw(DomainError(tail_tol, "inverse-norm filter (power $power) inadmissible on the probe words; " *
                                    "probe log Z ∈ [$(round(-spread[2]; sigdigits = 3)), $(round(-spread[1]; sigdigits = 3))]" *
                                    "$(isnothing(cap) ? "" : " (capped at $cap)"); candidates:\n  " * join(rejected, "\n  ")))
    end
    info = (filter_ranks = bond_dimensions(best.F), tail_tol = best.tol, probe_rms = best.rms, probe_max = best.max,
            scale_gap = best.scale_gap, rounding_error = best.rounding, cross = diag)
    return best.F, info
end

# inverse_norm_filter, redrawn up to `retries` times after a DomainError: the cross and the probe words are random, and
# a filter that just misses the probe tolerance usually passes with fresh draws (later attempts continue rng's stream).
# Returns (FiniteDisorderFilter, info) with info.retries the failed attempts; rethrows the last DomainError
function retried_inverse_norm_filter(ψ::FiniteDisorderMPS; retries::Int = 3, rng::AbstractRNG = Random.default_rng(), kwargs...)
    retries >= 0 || throw(ArgumentError("retries should be nonnegative"))
    for attempt in 0:retries
        try
            F, info = inverse_norm_filter(ψ; rng = rng, kwargs...)
            return F, merge(info, (retries = attempt,))
        catch err
            (err isa DomainError && attempt < retries) || rethrow()
        end
    end
end

#==========================================================================================
 The residual energy E_res(u) ≈ ⟨H₁⟩_u
==========================================================================================#

# Shifted Hamiltonian and residual energy of ψ for the implicit step (port of normalized_shift_and_energy):
#   1. the one-site shift s and H₁ = H - s (energy_shift);
#   2. R(u) = √P(u) ⟨y_u|H₁|y_u⟩ by SRC (src_energy, sketch and rounding rank max(energy_rank, 2));
#   3. G(u) ≈ Z(u)⁻¹ (inverse_norm_filter, power -1, redrawn up to filter_retries times: retried_inverse_norm_filter);
#   4. √P(u) E_res(u) = R(u) G(u) by the scalar-pair SRC, sketch up to energy_rank + min(16, max(4, energy_rank ÷ 2)), rounded
#      to energy_rank; then √P is divided out.
# energy_rank = 0: shift only (E_res = nothing, so G = H₁). Each stage draws from its own random stream (seeded from rng).
# Returns (H₁::FiniteDisorderMPO, E_res::Union{Nothing, FiniteDisorderFilter}, info) with E_res(u) = scalar_value(E_res, u),
# and info = (shift, energy, filter, pair) the EnergyShift and the infos of the three stages
function normalized_shift_and_energy(ψ::FiniteDisorderMPS, J::FiniteJordanMPO; energy_rank::Int, filter_max_rank::Int = max(energy_rank, 1),
                                     cross_width::Int = 2 * filter_max_rank, cross_cycles::Int = 3, filter_tail_tol::Real = 1e-6,
                                     max_phase::Real = 0.5, filter_cap = nothing, filter_retries::Int = 3, rng::AbstractRNG = Random.default_rng(),
                                     to::TimerOutput = TimerOutput())
    energy_rank >= 0 || throw(ArgumentError("energy_rank should be nonnegative"))
    @timeit to "energy_shift" shift, H1 = energy_shift(ψ, J; to = to)
    energy_rank == 0 && return H1, nothing, (shift = shift, energy = nothing, filter = nothing, pair = nothing)
    rng_energy, rng_filter, rng_pair = (Xoshiro(rand(rng, UInt64)) for _ in 1:3)
    rank = max(energy_rank, 2)                                # the energy SRC needs rank >= 2; the pair enforces the cap
    @timeit to "src_energy" R, einfo = src_energy(ψ, H1; max_rank = rank, round_rank = rank, rng = rng_energy, to = to)
    @timeit to "inverse_norm_filter" G, finfo = retried_inverse_norm_filter(ψ; retries = filter_retries, power = -1.0, width = cross_width,
                                                                            cycles = cross_cycles, max_rank = filter_max_rank,
                                                                            tail_tol = filter_tail_tol, max_phase = max_phase,
                                                                            cap = filter_cap, rng = rng_filter, to = to)
    @timeit to "src_pair" E, pinfo = src_scalar_pair(R, G; max_rank = energy_rank + min(16, max(4, energy_rank ÷ 2)),
                                                     round_rank = energy_rank, rng = rng_pair, to = to)
    Eres = unweighted_train(E)
    all(i -> all(f -> all(isfinite, dense_block(f)), Eres[i]), 1:length(Eres)) && isfinite(Eres.log_scale) ||
        throw(DomainError(Eres.log_scale, "nonfinite residual energy"))
    return H1, Eres, (shift = shift, energy = einfo, filter = finfo, pair = pinfo)
end

normalized_shift_and_energy(ψ::FiniteDisorderMPS, Hs::DisorderMPOHam; kwargs...) =
    normalized_shift_and_energy(ψ, FiniteJordanMPO(Hs, ψ.sectors); kwargs...)
