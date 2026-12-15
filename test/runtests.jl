using Test, TensorKit, DisorderKit, LinearAlgebra, Random, StatsBase
import MPSKit, JLD2

# ---- Dense reference: the conditional state ψ_w as a vector (site 1 fastest) and on-site operators on the full space

function dense_state(ψ, word)
    As = [ComplexF64.(convert(Array, ψ[i, p])) for (i, p) in enumerate(word)]
    v = As[1]
    for A in As[2:end]
        @tensor w[a, s, t, b] := v[a, s, c] * A[c, t, b]
        v = reshape(w, size(w, 1), size(w, 2) * size(w, 3), size(w, 4))
    end
    return vec(v[1, :, 1])
end
site_op(O, i, d, L) = kron(Matrix(1.0I, d^(L-i), d^(L-i)), O, Matrix(1.0I, d^(i-1), d^(i-1)))
labels(q, L) = [sum(q[I[i]] for i in 1:L) for I in CartesianIndices(ntuple(_ -> length(q), L))][:]

# ψ_w normalized and, with charges q, projected onto its most likely total charge
function reference_state(ψ, word, q)
    v = dense_state(ψ, word)
    L = length(word)
    if !isnothing(q)
        N = labels(q, L)
        pN = Dict(n => sum(abs2, v[N .== n]) for n in unique(N))
        v = v .* (N .== argmax(n -> pN[n], collect(keys(pN))))
    end
    return v / LinearAlgebra.norm(v)
end
expect(v, M) = dot(v, M * v)
function entropies(v, d, L)
    map(1:L-1) do k
        λ = svdvals(reshape(v, d^k, d^(L-k))) .^ 2
        λ = λ[λ .> 1e-14]
        -sum(λ .* log.(λ))
    end
end

# ---- Small test states

# Bose-Hubbard without symmetry, from a product state that mixes particle numbers: the conditional states are
# superpositions of N, so projection matters
function mixed_bh_state(; L = 4, nmax = 3)
    Hs = DisorderKit.random_bose_hubbard([0.3], [1.0], [0.3, 0.7]; nmax)
    v = normalize(ComplexF64[1, 1, 0.7, 0.2])
    W = TensorMap(reshape(v, 1, nmax + 1, 1), ℂ^1 ⊗ ℂ^(nmax + 1) ← ℂ^1)
    site_ps, sectors = DisorderKit.site_sectors(Hs, [0.5, 0.5], L)
    ψ0 = DisorderKit.FiniteDisorderMPS([[W for _ in p] for p in site_ps], site_ps, sectors)
    alg = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = 8, order = 2, maxiter = 5, convtol = 1e-12)
    ψ, _, _ = DisorderKit.groundstate(ψ0, Hs, 0.02, alg)
    n = TensorMap(ComplexF64.(diagm(0:nmax)), ℂ^(nmax + 1) ← ℂ^(nmax + 1))
    x = TensorMap(ComplexF64.(diagm(1 => sqrt.(1:nmax)) + diagm(-1 => sqrt.(1:nmax))), ℂ^(nmax + 1) ← ℂ^(nmax + 1))   # a + a†
    return ψ, Hs, n, x, collect(0:nmax)
end

# U(1)-symmetric Bose-Hubbard at filling 1 from the Mott state
function u1_bh_state(; L = 4, nmax = 3)
    Hs = DisorderKit.random_bose_hubbard([0.3], [1.0], [-0.2, 0.2]; nmax, symmetry = U1Irrep, filling = 1)
    alg = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = 8, order = 2, maxiter = 5, convtol = 1e-12)
    ψ, _, _ = DisorderKit.groundstate(DisorderKit.mott_state(Hs, [0.5, 0.5], L; filling = 1), Hs, 0.02, alg)
    P = space(Hs.Ds[1], 1)
    pP = DisorderKit.basis_order(P, [U1Irrep(k - 1) for k in 0:nmax])
    n = TensorMap(ComplexF64.(diagm(0:nmax))[pP, pP], P ← P)
    return ψ, Hs, n, collect(0:nmax)[pP]
end

all_words(ψ) = [collect(w) for w in Iterators.product(eachindex.(ψ.ps)...)]

@testset "DisorderKit" begin
    L = 4
    ψm, _, n_m, x_m, q_m = mixed_bh_state(; L)
    ψu, _, n_u, q_u = u1_bh_state(; L)
    blocks = [a:b for a in 1:L for b in a:L]

    @testset "conditional observables vs dense ED" begin
        for (ψ, ops, q, proj) in ((ψm, (n_m, x_m), q_m, nothing), (ψm, (n_m,), q_m, q_m), (ψu, (n_u,), q_u, nothing))
            d = length(q)
            for word in all_words(ψ)[1:5]
                v = reference_state(ψ, word, proj)
                for O in ops
                    M = ComplexF64.(convert(Array, O))
                    ref = [real(expect(v, site_op(M, i, d, L))) for i in 1:L]
                    @test DisorderKit.conditional_expectation_value(ψ, word, O; charges = proj) ≈ ref atol = 1e-10
                    F = DisorderKit.conditional_block_fluctuations(ψ, word, O, blocks; charges = proj)
                    Fref = map(blocks) do b
                        X = sum(site_op(M, i, d, L) for i in b)
                        real(expect(v, X * X) - expect(v, X)^2)
                    end
                    @test F ≈ Fref atol = 1e-10
                    # blocks with a common left edge share one sweep: the same as one block at a time
                    @test F ≈ [only(DisorderKit.conditional_block_fluctuations(ψ, word, O, [b]; charges = proj)) for b in blocks] atol = 1e-12
                end
                @test DisorderKit.conditional_entanglement_entropy(ψ, word; charges = proj) ≈ entropies(v, d, L) atol = 1e-9
            end
        end
        # projection needs a charge conserving operator
        @test_throws ArgumentError DisorderKit.conditional_expectation_value(ψm, all_words(ψm)[1], x_m; charges = q_m)
    end

    @testset "exact disorder averages vs enumeration" begin
        words = all_words(ψm)
        P(w) = prod(ψm.ps[i][p] for (i, p) in enumerate(w))
        vs = [dense_state(ψm, w) for w in words]
        Zw = [sum(abs2, v) for v in vs]                 # the averages weight every word by its norm Z(w)
        weight = [P(w) * Z for (w, Z) in zip(words, Zw)]
        avg(f) = sum(weight[k] * f(vs[k] / sqrt(Zw[k])) for k in eachindex(words)) / sum(weight)
        d = length(q_m)
        M = ComplexF64.(convert(Array, x_m))
        @test DisorderKit.expectation_value(ψm, x_m) ≈ [real(avg(v -> expect(v, site_op(M, i, d, L)))) for i in 1:L] atol = 1e-10
        for (i, j) in ((1, 2), (1, 4), (2, 4))
            ref = real(avg(v -> expect(v, site_op(M, i, d, L) * site_op(M, j, d, L))))
            @test DisorderKit.correlator(ψm, x_m, x_m, i, j)[end] ≈ ref atol = 1e-10
        end
    end

    @testset "disorder_average" begin
        f(w) = DisorderKit.conditional_expectation_value(ψm, w, n_m)
        words = all_words(ψm)
        P(w) = prod(ψm.ps[i][p] for (i, p) in enumerate(w))
        m, err, v = DisorderKit.disorder_average(f, ψm; n_samples = 1000)   # all words enumerated
        mref = sum(P(w) .* f(w) for w in words)
        @test m ≈ mref atol = 1e-12
        @test all(iszero, err)
        @test v ≈ sum(P(w) .* f(w) .^ 2 for w in words) .- mref .^ 2 atol = 1e-12
        # sampled: a different estimate of the same mean
        ms, errs, _ = DisorderKit.disorder_average(f, ψm; n_samples = length(words) - 1, rng = Xoshiro(7))
        @test all(errs .> 0)
        @test all(abs.(ms .- mref) .<= 5 .* errs .+ 1e-12)
        # scalar quantities work as well
        s, s_err, _ = DisorderKit.disorder_average(w -> sum(f(w)), ψm)
        @test s ≈ sum(mref) && s_err == 0
    end

    @testset "Hamiltonian MPO and per-word energies" begin
        # Transverse-field Ising chain with exponentially decaying couplings: A = λ passes a bond term through a site,
        # H_w = -Σ h X_i - Σ_{i<j} J_{w_i} λ^{j-i-1} Z_i Z_j (coupling from the sector of the left site).
        # (Lh, not L: nested testsets share the scope of the outer one)
        Lh, λ = 5, 0.6
        Js, hs = [1.0, 0.4], [1.0, 0.7]
        base = DisorderKit.random_transverse_field_ising(Js, hs)
        A = TensorMap(reshape(ComplexF64[λ 0; 0 λ], 1, 2, 2, 1), ℂ^1 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^1)
        Hs = DisorderKit.DisorderMPOHam(fill(A, 4), base.Rs, base.Ls, base.Ds)
        sectors = vec(collect(Iterators.product(hs, Js)))                      # (h, J), h fastest
        ψi = DisorderKit.FiniteDisorderMPS(Hs, fill(0.25, 4), Lh, 2, 4)
        ψ = DisorderKit.FiniteDisorderMPS([[B + 0.3 * randn(Xoshiro(i), ComplexF64, space(B)) for B in ψi[i]] for i in 1:Lh], ψi.ps, ψi.sectors)
        X, Z = ComplexF64[0 1; 1 0], ComplexF64[1 0; 0 -1]
        J = DisorderKit.FiniteJordanMPO(Hs, ψ.sectors)
        words = [collect(Tuple(I)) for I in CartesianIndices(Tuple(length.(ψ.ps)))][:]
        Eavg, Zavg = 0.0, 0.0
        for w in words
            hw = [sectors[ψ.sectors[i][w[i]]] for i in 1:Lh]
            Hw = -sum(hw[i][1] * site_op(X, i, 2, Lh) for i in 1:Lh) -
                 sum(hw[i][2] * λ^(j-i-1) * site_op(Z, i, 2, Lh) * site_op(Z, j, 2, Lh) for i in 1:Lh for j in i+1:Lh)
            v = dense_state(ψ, w)
            nv = real(v' * v)
            E, E2 = real(v' * Hw * v) / nv, real(v' * Hw^2 * v) / nv
            m = DisorderKit.conditional_energy_moments(ψ, w, J)
            @test m.E ≈ E atol = 1e-10
            @test m.E2 ≈ E2 atol = 1e-9
            @test m.logZ ≈ log(nv) atol = 1e-10
            @test DisorderKit.conditional_centered_variance(ψ, w, J)[1] ≈ E2 - E^2 atol = 1e-9
            Pw = prod(ψ.ps[i][w[i]] for i in 1:Lh)
            Eavg += Pw * real(v' * Hw * v)
            Zavg += Pw * nv
        end
        @test DisorderKit.energy(ψ, Hs) ≈ Eavg / Zavg atol = 1e-10
        # K = η I + c (H - Σ ε): linear in its parts
        H = DisorderKit.finite_hamiltonian_mpo(Hs, ψ.sectors)
        K = DisorderKit.finite_hamiltonian_mpo(Hs, ψ.sectors; coefficient = 0.3, identity_share = 1.7,
                                               onsite_shift = [fill(0.1 * i, length(p)) for (i, p) in enumerate(ψ.ps)])
        @test real(DisorderKit.mpo_expectation(ψ, K)) ≈ 1.7 + 0.3 * (real(DisorderKit.mpo_expectation(ψ, H)) - 0.1 * sum(1:Lh)) atol = 1e-10

        # Near an eigenstate the centered variance stays accurate where ⟨H²⟩ - ⟨H⟩² cancels: one-sector golden chain
        Hf = DisorderKit.golden_chain([1.0])
        P = space(Hf.Ds[1], 1)
        P_I = zeros(ComplexF64, P ⊗ P ← P ⊗ P)
        block(P_I, FibonacciAnyon(:I)) .= 1
        Hm = MPSKit.FiniteMPOHamiltonian(fill(P, 8), ((i, i + 1) => -P_I for i in 1:7)...)
        ψr = MPSKit.FiniteMPS(randn, ComplexF64, 8, P, Vect[FibonacciAnyon](:I => 4, :τ => 4))
        ψd, = MPSKit.find_groundstate(ψr, Hm, MPSKit.DMRG(; verbosity = 0, tol = 1e-12))
        ψf = DisorderKit.FiniteDisorderMPS(ψd, Hf, [1.0])
        var, E = DisorderKit.conditional_centered_variance(ψf, ones(Int, 8), DisorderKit.FiniteJordanMPO(Hf, ψf.sectors))
        @test E ≈ real(MPSKit.expectation_value(ψd, Hm)) atol = 1e-10
        @test 0 <= var < 1e-10
    end

    @testset "implicit ITE: one-site energy shift" begin
        # Marginals of the energy and the norm against enumeration of all words, on non-normalized states (the outer
        # testset's locals, e.g. L, are not reassigned)
        perturbed(ψi, rng) = DisorderKit.FiniteDisorderMPS([[A + 0.3 * randn(rng, ComplexF64, space(A)) for A in ψi[i]] for i in 1:length(ψi)],
                                                           ψi.ps, ψi.sectors)
        Hs = DisorderKit.random_transverse_field_ising([1.0, 0.5], [1.0, 0.5])
        Hf = DisorderKit.golden_chain([1.0, 0.5])
        ψr = MPSKit.FiniteMPS(randn, ComplexF64, 5, space(Hf.Ds[1], 1), Vect[FibonacciAnyon](:I => 2, :τ => 2))
        for (ψ, H) in ((perturbed(DisorderKit.FiniteDisorderMPS(Hs, fill(0.25, 4), 4, 2, 4), Xoshiro(2)), Hs),
                       (perturbed(DisorderKit.FiniteDisorderMPS(ψr, Hf, [0.3, 0.7]), Xoshiro(5)), Hf))
            Ls = length(ψ)
            J = DisorderKit.FiniteJordanMPO(H, ψ.sectors)
            sh, H1 = DisorderKit.energy_shift(ψ, J)
            words = [collect(Tuple(I)) for I in CartesianIndices(Tuple(length.(ψ.ps)))][:]
            P(w) = prod(ψ.ps[i][w[i]] for i in 1:Ls)
            mom = Dict(w => DisorderKit.conditional_energy_moments(ψ, w, J; second = false) for w in words)
            Nw(w) = mom[w].E * exp(mom[w].logZ)
            Zw(w) = exp(mom[w].logZ)
            @test sh.mean ≈ sum(P(w) * Nw(w) for w in words) / sum(P(w) * Zw(w) for w in words) atol = 1e-12
            for i in 1:Ls, p in eachindex(ψ.ps[i])
                ws = filter(w -> w[i] == p, words)
                @test sh.conditional[i][p] ≈ sum(P(w) * Nw(w) for w in ws) / sum(P(w) * Zw(w) for w in ws) atol = 1e-12
                @test sh.epsilon[i][p] ≈ real(sh.conditional[i][p] - (Ls - 1) / Ls * sh.mean)
            end
            # H₁ = H - s(u) shifts every word energy by s(u)
            @test all(w -> isapprox(DisorderKit.conditional_energy_moments(ψ, w, H1; second = false).E,
                                    mom[w].E - DisorderKit.shift_value(sh, w); atol = 1e-12), words)
        end
    end

    @testset "SRC: energy and scalar-pair sources" begin
        perturbed(ψi, rng) = DisorderKit.FiniteDisorderMPS([[A + 0.3 * randn(rng, ComplexF64, space(A)) for A in ψi[i]] for i in 1:length(ψi)],
                                                           ψi.ps, ψi.sectors)
        Hs = DisorderKit.random_transverse_field_ising([1.0, 0.5], [1.0, 0.5])
        Hf = DisorderKit.golden_chain([1.0, 0.5])
        ψr = MPSKit.FiniteMPS(randn, ComplexF64, 5, space(Hf.Ds[1], 1), Vect[FibonacciAnyon](:I => 2, :τ => 2))
        ψt = perturbed(DisorderKit.FiniteDisorderMPS(Hs, fill(0.25, 4), 5, 2, 4), Xoshiro(2))
        for (ψ, H) in ((ψt, Hs), (perturbed(DisorderKit.FiniteDisorderMPS(ψr, Hf, [0.3, 0.7]), Xoshiro(5)), Hf))
            Ls = length(ψ)
            _, H1 = DisorderKit.energy_shift(ψ, H)
            words = [collect(Tuple(I)) for I in CartesianIndices(Tuple(length.(ψ.ps)))][:]
            sqrtP = [sqrt(prod(ψ.ps[i][w[i]] for i in 1:Ls)) for w in words]
            mom = [DisorderKit.conditional_energy_moments(ψ, w, H1; second = false) for w in words]
            # √P(w) ⟨ψ_w|H₁|ψ_w⟩
            R, = DisorderKit.src_energy(ψ, H1; max_rank = 64, rtol = 1e-13, rng = Xoshiro(1))
            ref = sqrtP .* [m.E * exp(m.logZ) for m in mom]
            @test maximum(abs, [DisorderKit.scalar_value(R, w) for w in words] .- ref) < 1e-12 * maximum(abs, ref)
            # R ⊙ Z⁻¹ = √P(w) E(w), with the exact inverse-norm filter of L = 5
            F, = DisorderKit.normalization_filter(ψ; power = -1.0, max_rank = 64, width = 64, tail_tol = 1e-14, rng = Xoshiro(3))
            E, = DisorderKit.src_scalar_pair(R, F; max_rank = 64, rng = Xoshiro(4))
            ref = sqrtP .* [m.E for m in mom]
            @test maximum(abs, [DisorderKit.scalar_value(E, w) for w in words] .- ref) < 1e-12 * maximum(abs, ref)
            _, rinfo = DisorderKit.src_scalar_pair(R, F; max_rank = 64, round_rank = 1, rng = Xoshiro(4))
            @test rinfo.rounding_error > 0
        end
        # Khatri-Rao prefix primitive against the explicit site tensor M_i : V_i ← R_i ⊗ X_i
        A, = DisorderKit.rescale_layers(ψt.opp)
        _, H1 = DisorderKit.energy_shift(ψt, Hs)
        R, = DisorderKit.src_energy(ψt, H1; max_rank = 64, rng = Xoshiro(1))
        G, = DisorderKit.sector_matrices(R)
        g = [sqrt.(p) for p in ψt.ps]
        for P in (DisorderKit.EnergySource(A, H1.opp, g), DisorderKit.PairSource(G, G, g)), i in 2:3
            M = DisorderKit.dense(P, i)
            q, dV, dR = length(g[i]), dim(DisorderKit.left_space(P, i)), dim(DisorderKit.right_space(P, i))
            C = randn(Xoshiro(i), ComplexF64, ℂ^3 ← DisorderKit.left_space(P, i))
            Ω = randn(Xoshiro(i), ComplexF64, q, 3)
            Md, Cd = reshape(block(M, Trivial()), dV, dR, q), block(C, Trivial())
            ref = [sum(Cd[k, v] * Md[v, w, x] * Ω[x, k] for v in 1:dV, x in 1:q) for k in 1:3, w in 1:dR]
            @test block(DisorderKit.apply_prefix(P, i, C, Ω), Trivial()) ≈ ref
        end
    end

    @testset "implicit ITE: inverse-norm filter" begin
        perturbed(ψi, rng) = DisorderKit.FiniteDisorderMPS([[A + 0.3 * randn(rng, ComplexF64, space(A)) for A in ψi[i]] for i in 1:length(ψi)],
                                                           ψi.ps, ψi.sectors)
        Hs = DisorderKit.random_transverse_field_ising([1.0, 0.5], [1.0, 0.5])
        Hf = DisorderKit.golden_chain([1.0, 0.5])
        ψr = MPSKit.FiniteMPS(randn, ComplexF64, 6, space(Hf.Ds[1], 1), Vect[FibonacciAnyon](:I => 2, :τ => 2))
        Random.seed!(1)                                    # the random isometries of the state
        ψt = perturbed(DisorderKit.FiniteDisorderMPS(Hs, fill(0.25, 4), 6, 2, 4), Xoshiro(2))
        for ψ in (ψt, perturbed(DisorderKit.FiniteDisorderMPS(ψr, Hf, [0.3, 0.7]), Xoshiro(5)))
            words = [collect(Tuple(I)) for I in CartesianIndices(Tuple(length.(ψ.ps)))][:]
            logZ = DisorderKit.normalization_residuals(ψ, words)
            logf(F) = [DisorderKit.filter_log_amplitude(F, w) for w in words]
            # a cross of width 64 enumerates every cut of L = 6: Z^power exactly
            for power in (-1.0, -0.5)
                F, info = DisorderKit.inverse_norm_filter(ψ; power, width = 64, max_rank = 64, rng = Xoshiro(1))
                @test maximum(abs, logf(F) .- power .* logZ) < 1e-12
                @test info.tail_tol == 1e-6 && info.probe_max < 1e-12 && info.cross.large_phase == 0
            end
            # soft cap: the filter follows the capped target
            F, = DisorderKit.inverse_norm_filter(ψ; width = 64, max_rank = 64, cap = 0.5, rng = Xoshiro(1))
            @test maximum(abs, logf(F) .- DisorderKit.soft_cap.(-logZ, 0.5)) < 1e-5
        end
        # Rank-limited: the ladder trades tail tolerance for admissible probes; a too strict probe tolerance fails closed
        F, info = DisorderKit.inverse_norm_filter(ψt; width = 64, max_rank = 8, rng = Xoshiro(1))
        @test maximum(info.filter_ranks) == 8 && info.probe_max <= 0.25 && info.rounding_error > 0
        @test_throws DomainError DisorderKit.inverse_norm_filter(ψt; width = 64, max_rank = 8, probe_tol = 1e-3, rng = Xoshiro(1))
        err = try DisorderKit.inverse_norm_filter(ψt; width = 64, max_rank = 8, probe_tol = 1e-3, rng = Xoshiro(1)) catch e; e end
        @test occursin("max residual", err.msg) && occursin("scale gap", err.msg)   # why every candidate was rejected
        # The rounding is the L²(P)-optimal truncation of the weighted cores, its error the relative L²(P) error
        F, = DisorderKit.inverse_norm_filter(ψt; width = 64, max_rank = 64, rng = Xoshiro(1))
        c = DisorderKit.weighted_real_cores(F, ψt.ps)
        l, err = DisorderKit.round_real_train!(c, F.log_scale; cap = 3)
        Fr = DisorderKit.unweighted_filter(c, l, ψt.ps, ComplexSpace)
        words = [collect(Tuple(I)) for I in CartesianIndices(Tuple(length.(ψt.ps)))][:]
        P = [prod(ψt.ps[i][w[i]] for i in 1:6) for w in words]
        f, fr = (map(w -> exp(DisorderKit.filter_log_amplitude(G, w)), words) for G in (F, Fr))
        @test sqrt(sum(P .* (f .- fr) .^ 2) / sum(P .* f .^ 2)) ≈ err rtol = 1e-8
        @test exp(l) ≈ sqrt(sum(P .* fr .^ 2)) rtol = 1e-10
    end

    @testset "implicit ITE: residual energy" begin
        perturbed(ψi, rng) = DisorderKit.FiniteDisorderMPS([[A + 0.3 * randn(rng, ComplexF64, space(A)) for A in ψi[i]] for i in 1:length(ψi)],
                                                           ψi.ps, ψi.sectors)
        Random.seed!(1)
        Hs = DisorderKit.random_transverse_field_ising([1.0, 0.5], [1.0, 0.5])
        Hf = DisorderKit.golden_chain([1.0, 0.5])
        ψr = MPSKit.FiniteMPS(randn, ComplexF64, 5, space(Hf.Ds[1], 1), Vect[FibonacciAnyon](:I => 2, :τ => 2))
        # E_res(u) = ⟨H₁⟩_u at full rank (16 for the RTFIM, 4 for the golden chain on L = 5); the L²(P) residual of
        # ⟨H₁⟩_u - Re E_res(u) decreases with the rank, and rank 0 is the shift only
        for (ψ, H, ranks) in ((perturbed(DisorderKit.FiniteDisorderMPS(Hs, fill(0.25, 4), 5, 2, 4), Xoshiro(2)), Hs, (0, 4, 8, 16)),
                              (perturbed(DisorderKit.FiniteDisorderMPS(ψr, Hf, [0.3, 0.7]), Xoshiro(5)), Hf, (0, 2, 4)))
            words = [collect(Tuple(I)) for I in CartesianIndices(Tuple(length.(ψ.ps)))][:]
            P = [prod(ψ.ps[i][w[i]] for i in eachindex(w)) for w in words]
            residuals = map(ranks) do D
                H1, E, info = DisorderKit.normalized_shift_and_energy(ψ, H; energy_rank = D, filter_max_rank = 64, cross_width = 64,
                                                                      rng = Xoshiro(1))
                @test isnothing(E) == (D == 0)
                e = [DisorderKit.conditional_energy_moments(ψ, w, H1; second = false).E for w in words]
                r = isnothing(E) ? e : e .- real.(DisorderKit.scalar_value.(Ref(E), words))
                sqrt(sum(P .* r .^ 2))
            end
            @test issorted(residuals; rev = true)
            @test last(residuals) < 1e-12
        end
    end

    @testset "implicit ITE: two-site linear solve" begin
        # Dense MPO of one word (site 1 fastest, as dense_state)
        function dense_mpo(H, word)
            Ws = [ComplexF64.(convert(Array, H[i, p])) for (i, p) in enumerate(word)]
            M = Ws[1][1, :, :, :]
            for W in Ws[2:end]
                @tensor N[s1, s2, t1, t2, j] := M[s1, t1, k] * W[k, s2, t2, j]
                M = reshape(N, size(N, 1) * size(N, 2), size(N, 3) * size(N, 4), size(N, 5))
            end
            return M[:, :, 1]
        end
        perturbed(ψi, rng) = DisorderKit.FiniteDisorderMPS([[A + 0.3 * randn(rng, ComplexF64, space(A)) for A in ψi[i]] for i in 1:length(ψi)],
                                                           ψi.ps, ψi.sectors)
        Random.seed!(1)
        Hs = DisorderKit.random_transverse_field_ising([1.0, 0.5], [1.0, 0.5])
        ψt = perturbed(DisorderKit.FiniteDisorderMPS(Hs, fill(0.25, 4), 4, 2, 4), Xoshiro(2))
        ψb, Hb, = u1_bh_state(; L = 4, nmax = 2)
        dτ, θ = 0.5, 0.5
        # At full rank the sweeps solve (I + θ dτ G(u)) x(u) = (I - (1-θ) dτ G(u)) y(u) for every word, G = H₁ - Re E_res
        # (E_res = nothing: G = H₁), without symmetry and with U₁
        for (ψ, H, rank) in ((ψt, Hs, 4), (ψt, Hs, 0), (ψb, Hb, 2))
            J = DisorderKit.FiniteJordanMPO(H, ψ.sectors)
            H1, E, info = DisorderKit.normalized_shift_and_energy(ψ, J; energy_rank = rank, filter_max_rank = 64, cross_width = 64,
                                                                  rng = Xoshiro(1))
            x, stats = DisorderKit.implicit_linear_step(ψ, J, info.shift, E; dτ, θ, maxD = 256, krylov_tol = 1e-13, krylov_maxiter = 400)
            @test all(s -> s.misses == 0, stats)
            words = [collect(Tuple(I)) for I in CartesianIndices(Tuple(length.(ψ.ps)))][:]
            err = maximum(words) do w
                G = dense_mpo(H1, w) - (isnothing(E) ? 0 : real(DisorderKit.scalar_value(E, w))) * I
                xw = (I + θ * dτ * G) \ ((I - (1 - θ) * dτ * G) * dense_state(ψ, w))
                norm(dense_state(x, w) - xw) / norm(xw)
            end
            @test err < 1e-10
        end
        # Truncated solve: the bond dimension is capped and the discarded weight reported
        J = DisorderKit.FiniteJordanMPO(Hs, ψt.sectors)
        _, E, info = DisorderKit.normalized_shift_and_energy(ψt, J; energy_rank = 4, filter_max_rank = 64, cross_width = 64, rng = Xoshiro(1))
        x, stats = DisorderKit.implicit_linear_step(ψt, J, info.shift, E; dτ, θ, maxD = 3)
        @test all(s -> s.keep_max <= 3 && s.discarded_max > 0, stats)
        @test maximum(dim(space(x[i, 1], 3)) for i in 1:3) <= 3
        # Anyons: one step of the golden chain lowers the energy
        Hf = DisorderKit.golden_chain([1.0, 0.5])
        ψf = DisorderKit.FiniteDisorderMPS(MPSKit.FiniteMPS(randn, ComplexF64, 6, space(Hf.Ds[1], 1), Vect[FibonacciAnyon](:I => 2, :τ => 2)),
                                           Hf, [0.3, 0.7])
        Jf = DisorderKit.FiniteJordanMPO(Hf, ψf.sectors)
        _, E, info = DisorderKit.normalized_shift_and_energy(ψf, Jf; energy_rank = 4, filter_max_rank = 16, cross_width = 32, rng = Xoshiro(1))
        x, stats = DisorderKit.implicit_linear_step(ψf, Jf, info.shift, E; dτ = 0.3, maxD = 16)
        @test all(s -> s.misses == 0, stats)
        @test DisorderKit.energy(x, Hf) < DisorderKit.energy(ψf, Hf) - 0.05
    end

    @testset "implicit ITE: norm reset and the full step" begin
        perturbed(ψi, rng) = DisorderKit.FiniteDisorderMPS([[A + 0.3 * randn(rng, ComplexF64, space(A)) for A in ψi[i]] for i in 1:length(ψi)],
                                                           ψi.ps, ψi.sectors)
        Random.seed!(1)
        Hs = DisorderKit.random_transverse_field_ising([1.0, 0.5], [1.0, 0.5])
        ψt = perturbed(DisorderKit.FiniteDisorderMPS(Hs, fill(0.25, 4), 4, 2, 4), Xoshiro(2))
        words = [collect(Tuple(I)) for I in CartesianIndices(Tuple(length.(ψt.ps)))][:]
        # The reset is the best rank-maxD approximation of f ⊙ x: exact at full rank with the exact Z^(-1/2)
        F, = DisorderKit.inverse_norm_filter(ψt; power = -0.5, width = 64, max_rank = 64, rng = Xoshiro(1))
        x = DisorderKit.weighted_tensors(ψt)
        rms(z) = DisorderKit.rms_log_norm(DisorderKit.unweighted_state(z, ψt), words)
        @test DisorderKit.rms_log_norm(ψt, words) > 0.5
        @test rms(DisorderKit.variational_filter_reset(x, F; maxD = 64)) < 1e-12
        @test 0 < rms(DisorderKit.variational_filter_reset(x, F; maxD = 3)) < 0.5
        # The full step: the reset runs above the threshold only, and then normalizes every word
        kw = (dτ = 0.5, maxD = 64, energy_rank = 4, filter_max_rank = 64, cross_width = 64, words = words)
        φ, info = DisorderKit.implicit_step(ψt, Hs; kw..., norm_reset_threshold = 0.0, rng = Xoshiro(3))
        @test info.reset && info.rms_log_norm > 1 && info.post_reset_rms_log_norm < 1e-10
        @test DisorderKit.rms_log_norm(φ, words) ≈ info.post_reset_rms_log_norm
        φ, info = DisorderKit.implicit_step(ψt, Hs; kw..., norm_reset_threshold = nothing, rng = Xoshiro(3))
        @test !info.reset && isnothing(info.post_reset_rms_log_norm) && isnothing(info.reset_filter) && info.loose_resets == 0
        # Redraws: none needed for an admissible filter; an impossible (negative) probe tolerance still fails after them
        F, finfo = DisorderKit.retried_inverse_norm_filter(ψt; power = -0.5, width = 64, max_rank = 64, rng = Xoshiro(1))
        @test finfo.retries == 0
        @test_throws DomainError DisorderKit.retried_inverse_norm_filter(ψt; retries = 2, width = 64, max_rank = 8, probe_tol = -1.0,
                                                                         rng = Xoshiro(1))
        # A reset filter too weak for the probe check (rank 1): loose passes lower the RMS of log Z instead of failing
        weak = (width = 2, max_rank = 1)
        @test_throws DomainError DisorderKit.inverse_norm_filter(ψt; power = -0.5, weak..., rng = Xoshiro(1))
        φ, finfo, loose = DisorderKit.norm_reset(ψt, words; maxD = 64, retries = 0, filter_kw = weak, rng = Xoshiro(1))
        @test loose >= 1 && DisorderKit.rms_log_norm(φ, words) < DisorderKit.rms_log_norm(ψt, words) / 2
        @test_throws DomainError DisorderKit.norm_reset(ψt, words; maxD = 64, retries = 0, loose_passes = 0, filter_kw = weak, rng = Xoshiro(1))
        @test length(info.linear) == 2 && all(s -> s.misses == 0, info.linear)
        # Anyons: the golden chain, sampled words
        Hf = DisorderKit.golden_chain([1.0, 0.5])
        ψf = DisorderKit.FiniteDisorderMPS(MPSKit.FiniteMPS(randn, ComplexF64, 6, space(Hf.Ds[1], 1), Vect[FibonacciAnyon](:I => 2, :τ => 2)),
                                           Hf, [0.3, 0.7])
        wf = DisorderKit.assessment_words(ψf.ps, 32; rng = Xoshiro(2))
        φ, info = DisorderKit.implicit_step(ψf, Hf; dτ = 0.3, maxD = 16, energy_rank = 4, filter_max_rank = 16, cross_width = 32,
                                            words = wf, norm_reset_threshold = 0.0, rng = Xoshiro(3))
        @test info.reset && info.post_reset_rms_log_norm < 1e-4
        @test DisorderKit.energy(φ, Hf) < DisorderKit.energy(ψf, Hf)
    end

    @testset "implicit ITE: ground state" begin
        # Rank settings relative to the cap (disorder_itebd ImplicitEnergyPolicy) and explicit overrides
        @test DisorderKit.stage_sizes(DisorderKit.Groundstate_FiniteImplicitITE(), 16) == (8, 8, 16)
        @test DisorderKit.stage_sizes(DisorderKit.Groundstate_FiniteImplicitITE(; energy_rank = 0, filter_rank_ratio = 1.0), 16) == (0, 16, 32)
        @test DisorderKit.stage_sizes(DisorderKit.Groundstate_FiniteImplicitITE(; filter_max_rank = 4, cross_width = 12), 16) == (8, 4, 12)
        # Per-word linear residuals: ~0 for the full-rank solve, not for a truncated one
        perturbed(ψi, rng) = DisorderKit.FiniteDisorderMPS([[A + 0.3 * randn(rng, ComplexF64, space(A)) for A in ψi[i]] for i in 1:length(ψi)],
                                                           ψi.ps, ψi.sectors)
        Random.seed!(1)
        Hs = DisorderKit.random_transverse_field_ising([1.0, 0.5], [1.0, 0.5])
        ψt = perturbed(DisorderKit.FiniteDisorderMPS(Hs, fill(0.25, 4), 4, 2, 4), Xoshiro(2))
        J = DisorderKit.FiniteJordanMPO(Hs, ψt.sectors)
        _, E, einfo = DisorderKit.normalized_shift_and_energy(ψt, J; energy_rank = 4, filter_max_rank = 64, cross_width = 64, rng = Xoshiro(1))
        words = [collect(Tuple(I)) for I in CartesianIndices(Tuple(length.(ψt.ps)))][:]
        residuals(maxD) = DisorderKit.word_linear_residuals(first(DisorderKit.implicit_linear_step(ψt, J, einfo.shift, E; dτ = 0.5, maxD,
                                                                                                   krylov_tol = 1e-13, krylov_maxiter = 400)),
                                                            ψt, J, einfo.shift, E, words; θ = 0.5, dτ = 0.5)
        @test maximum(residuals(64)) < 1e-10
        @test median(residuals(3)) > 1e-3

        # Random transverse-field Ising chain, L = 8: a short explicit warm-up, then implicit steps with dτ = 1 against the
        # exact free-fermion solution
        W = 0.8
        Js, hs, ps = [1.0, exp(-2W)], [1.0, exp(-2W)], fill(0.25, 4)
        H = DisorderKit.random_transverse_field_ising(Js, hs)
        Lr = 8
        ff = DisorderKit.sample_RTFIM(Lr, Js, hs; ps, n_samples = 10^5)
        @test ff.exact
        ψw, _, iw = DisorderKit.groundstate(DisorderKit.plus_state(H, ps, Lr), H, 0.1,
                                            DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = 8, maxiter = 30, convtol = 0.0))
        alg = DisorderKit.Groundstate_FiniteImplicitITE(; maxD = 16, maxiter = 15, convtol = 0.0)
        ψ, data, info = DisorderKit.groundstate(ψw, H, 1.0, alg)
        @test length(info.Es) == length(data) == length(info.filter_retries) == length(info.loose_resets) == 15
        @test sum(info.linear_misses) == 0
        @test abs(info.Es[end] - ff.E) < 5e-5 < abs(iw.Es[end] - ff.E)
        @test info.residual_rms[end] < 0.02
        @test maximum(maximum, info.bond_dimensions) <= 16
    end

    @testset "RTFIM with Z₂ symmetry" begin
        W, Lz = 0.8, 6
        Js, hs, ps = [1.0, exp(-2W)], [1.0, exp(-2W)], fill(0.25, 4)
        H0 = DisorderKit.random_transverse_field_ising(Js, hs)
        Hz = DisorderKit.random_transverse_field_ising(Js, hs; symmetry = Z2Irrep)
        @test_throws ArgumentError DisorderKit.random_transverse_field_ising(Js, hs; ϵ = 0.1, symmetry = Z2Irrep)
        # The two-site terms are the same operators up to the basis change Z ↔ X
        had = ComplexF64[1 1; 1 -1] / sqrt(2)
        bond(H, p) = (@tensor h[a, b, c, d] := convert(Array, H.Ls[p])[a, c, v] * convert(Array, H.Rs[p])[v, b, d]; reshape(h, 4, 4))
        for p in 1:4
            @test had * convert(Array, H0.Ds[p]) * had ≈ convert(Array, Hz.Ds[p])
            @test kron(had, had) * bond(H0, p) * kron(had, had) ≈ bond(Hz, p)
        end
        X0, Xz = -H0.Ds[1] / hs[1], -Hz.Ds[1] / hs[1]
        ψ0, ψz = DisorderKit.plus_state(H0, ps, Lz), DisorderKit.plus_state(Hz, ps, Lz)
        @test DisorderKit.energy(ψ0, H0) ≈ DisorderKit.energy(ψz, Hz)
        @test DisorderKit.product_expectation_value(ψ0, X0) ≈ 1
        # An odd number of flipped sites: |0…0⟩ has no definite parity
        up = TensorMap(ComplexF64[1, 0], ℂ^1 ⊗ ℂ^2, ℂ^1)
        ψup = DisorderKit.FiniteDisorderMPS([[up for _ in q] for q in ψ0.ps], ψ0.ps, ψ0.sectors)
        @test abs(DisorderKit.product_expectation_value(ψup, X0)) < 1e-14
        # Hybrid ITE with and without symmetry against the exact free-fermion solution
        ff = DisorderKit.sample_RTFIM(Lz, Js, hs; ps, n_samples = 10^5)
        explicit = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = 8, maxiter = 30, convtol = 0.0)
        implicit = DisorderKit.Groundstate_FiniteImplicitITE(; maxD = 16, maxiter = 25, convtol = 0.0)
        for (H, ψi, X) in ((H0, ψ0, X0), (Hz, ψz, Xz))
            ψw, = DisorderKit.groundstate(ψi, H, 0.1, explicit)
            ψ, _, info = DisorderKit.groundstate(ψw, H, 1.0, implicit)
            @test ff.exact && abs(info.Es[end] - ff.E) < 5e-5
            S, = DisorderKit.disorder_average(w -> DisorderKit.conditional_entanglement_entropy(ψ, w), ψ; n_samples = 10^4)
            @test S[Lz÷2] ≈ ff.Ss[Lz÷2] atol = 5e-3
            # Without symmetry the randomized compressions of the warm-up mix in ~1e-5 of the odd sector, which decays slowly
            @test DisorderKit.product_expectation_value(ψ, X) ≈ 1 atol = (H === Hz ? 1e-12 : 1e-4)
            @test maximum(maximum, info.bond_dimensions) <= 16
        end
    end

    @testset "checkpoints" begin
        dir = mktempdir()
        file = joinpath(dir, "state.jld2")
        Hf = DisorderKit.golden_chain([1.0, 0.5])
        ψf = DisorderKit.FiniteDisorderMPS(MPSKit.FiniteMPS(randn, ComplexF64, 4, space(Hf.Ds[1], 1), Vect[FibonacciAnyon](:I => 2, :τ => 2)),
                                           Hf, [0.3, 0.7])
        # Exact round trip for every sector type, with metadata
        for ψ in (ψm, ψu, ψf)
            DisorderKit.save_state(file, ψ; step = 7, E = -0.25)
            φ, meta = DisorderKit.load_state(file)
            @test all(i -> φ[i] == ψ[i], 1:length(ψ)) && φ.ps == ψ.ps && φ.sectors == ψ.sectors
            @test meta == (step = 7, E = -0.25)
        end
        JLD2.jldsave(joinpath(dir, "other.jld2"); x = 1)
        @test_throws ArgumentError DisorderKit.load_state(joinpath(dir, "other.jld2"))
        # Both algorithms write a checkpoint every checkpoint_every steps and at the last step; a run resumes from it
        Hs = DisorderKit.random_transverse_field_ising([1.0, 0.5], [1.0, 0.5])
        explicit = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = 8, maxiter = 3, convtol = 0.0, checkpoint_file = file,
                                                               checkpoint_every = 2)
        ψ, _, info = DisorderKit.groundstate(DisorderKit.plus_state(Hs, fill(0.25, 4), 4), Hs, 0.05, explicit)
        φ, meta = DisorderKit.load_state(file)
        @test meta.step == 3 && meta.E == info.Es[end] && meta.cap == 8
        @test all(i -> φ[i] == ψ[i], 1:4)
        implicit = DisorderKit.Groundstate_FiniteImplicitITE(; maxD = 8, maxiter = 2, convtol = 0.0, checkpoint_file = file)
        ψ, _, info = DisorderKit.groundstate(φ, Hs, 0.5, implicit)
        φ, meta = DisorderKit.load_state(file)
        @test meta.step == 2 && meta.E == info.Es[end] && all(i -> φ[i] == ψ[i], 1:4) && isnothing(info.stopped)
        @test !isfile(file * ".tmp")
        # A failed implicit step (here an inadmissible filter cross) stops the run with the last completed state
        failing = DisorderKit.Groundstate_FiniteImplicitITE(; maxD = 8, maxiter = 2, convtol = 0.0, max_phase = -1.0, checkpoint_file = file)
        ψs, data, info = @test_logs (:warn, r"Implicit step 1 failed") DisorderKit.groundstate(ψ, Hs, 0.5, failing)
        @test ψs === ψ && isempty(info.Es) && isempty(data)
        @test startswith(info.stopped, "step 1: DomainError") && occursin("inadmissible", info.stopped)
        φ, meta = DisorderKit.load_state(file)
        @test meta.step == 0 && all(i -> φ[i] == ψ[i], 1:4)
    end

    @testset "normalization filter: direct and partition, powers" begin
        # L = 4: every cut has at most 16 partial words on either side, so a cross of width 16 enumerates all words and the
        # filter |Z(w)|^power is exact (up to the partition compression for :partition)
        perturb(ψi, rng) = DisorderKit.FiniteDisorderMPS([[A + 0.5 * randn(rng, ComplexF64, space(A)) for A in ψi[i]] for i in 1:length(ψi)],
                                                         ψi.ps, ψi.sectors)   # perturbed isometries: Z(w) varies over the words
        function filter_errors(ψ, Us, normalization, power)
            words = [collect(Tuple(I)) for I in CartesianIndices(Tuple(length.(ψ.ps)))][:]
            logZ = [DisorderKit.conditional_log_norm(isnothing(Us) ? ψ : Us * ψ, w) for w in words]
            kw = (; normalization, max_rank = 16, width = 16, tail_tol = 1e-14, power, rng = Xoshiro(1))
            F, finfo = isnothing(Us) ? DisorderKit.normalization_filter(ψ; kw...) : DisorderKit.normalization_filter(ψ, Us; kw...)
            return maximum(abs, [DisorderKit.filter_log_amplitude(F, w) for w in words] .- power .* logZ), finfo
        end
        Hs = DisorderKit.random_transverse_field_ising([1.0, 0.5], [1.0, 0.5])
        ψ = perturb(DisorderKit.FiniteDisorderMPS(Hs, fill(0.25, 4), 4, 2, 3), Xoshiro(7))
        Us = DisorderKit.time_evolution_MPO(Hs, 0.1, ψ.sectors; N = 2)
        for normalization in (:direct, :partition), power in (-0.5, -1.0), U in (nothing, Us)
            err, finfo = filter_errors(ψ, U, normalization, power)
            @test err < 1e-10
            @test finfo.cross.large_phase == 0
            @test maximum(finfo.filter_ranks) > 1
        end
        # general sectors, direct queries: Fibonacci golden chain with two coupling sectors
        Hf = DisorderKit.golden_chain([1.0, 0.5])
        ψr = MPSKit.FiniteMPS(randn, ComplexF64, 4, space(Hf.Ds[1], 1), Vect[FibonacciAnyon](:I => 2, :τ => 2))
        ψf = perturb(DisorderKit.FiniteDisorderMPS(ψr, Hf, [0.5, 0.5]), Xoshiro(5))
        @test filter_errors(ψf, DisorderKit.time_evolution_MPO(Hf, 0.1, ψf.sectors; N = 2), :direct, -0.5)[1] < 1e-10
    end

    @testset "SRC: sketch strategies, leave-one-out estimators, prefix storage" begin
        rng = Xoshiro(1)
        # IncrementalQR against the factorization it replaces: full rank, rank deficient, saturated (more columns than rows)
        for (rows, Z) in [(30, randn(rng, ComplexF64, 30, 12)), (30, randn(rng, ComplexF64, 30, 4) * randn(rng, ComplexF64, 4, 10)),
                          (6, randn(rng, ComplexF64, 6, 9))]
            q = DisorderKit.IncrementalQR(rows)
            for cols in (1:3, 4:4, 5:size(Z, 2))
                DisorderKit.append_columns!(q, Z[:, cols])
            end
            Q = DisorderKit.explicit_Q(q)
            @test Q * q.R ≈ Z atol = 1e-12
            @test Q' * Q ≈ I atol = 1e-12
            @test DisorderKit.complement_norm(q, Z) < 1e-12
            rows == 30 && size(Z, 2) == 12 && @test q.Rinv ≈ inv(q.R) atol = 1e-10
        end
        # Full ITE steps with both strategies give the same conditional states (dense path and graded path)
        function overlap(ψ, φ, word)
            E, l = id(ComplexF64, space(ψ[1, 1], 1)), 0.0
            for (i, p) in enumerate(word)
                A, B = ψ[i, p], φ[i, p]
                @plansor E′[-2; -1] := A[1 3; -1] * conj(B[2 3; -2]) * E[2; 1]
                m = norm(E′, Inf)
                E, l = E′ / m, l + log(m)
            end
            return tr(E) * exp(l)
        end
        fidelity(ψ, φ, w) = abs(overlap(ψ, φ, w)) / sqrt(abs(overlap(ψ, ψ, w)) * abs(overlap(φ, φ, w)))
        Hs = DisorderKit.random_transverse_field_ising([1.0, 0.4], [1.0, 0.4])
        Hb = DisorderKit.random_bose_hubbard([0.3], [1.0], [-0.2, 0.2]; nmax = 3, symmetry = U1Irrep, filling = 1)
        for (ψ0, H) in ((DisorderKit.plus_state(Hs, fill(0.25, 4), 6), Hs), (DisorderKit.mott_state(Hb, [0.5, 0.5], 4; filling = 1), Hb))
            ψs = map((:incremental, :recompute)) do strategy
                alg = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = 8, maxiter = 3, convtol = 0.0, src_sketch_strategy = strategy)
                first(DisorderKit.groundstate(ψ0, H, 0.05, alg))
            end
            words = DisorderKit.assessment_words(ψs[1].ps, 32; rng = Xoshiro(2))
            @test all(w -> fidelity(ψs..., w) > 1 - 1e-10, words)
        end

        # Leave-one-out residuals: all strategies are exact at full rank and zero for columns in the span of the others;
        # for a deficient sketch with needed columns :prefix and :leverage approximate the exact :direct residuals
        full = randn(rng, ComplexF64, 30, 8)
        mixed = hcat(randn(rng, ComplexF64, 30, 3) * randn(rng, ComplexF64, 3, 6), randn(rng, ComplexF64, 30, 2))
        q = DisorderKit.IncrementalQR(30)
        DisorderKit.append_columns!(q, full)
        ρ = DisorderKit.direct_loo_residuals(full)
        @test DisorderKit.prefix_loo_residuals(full) ≈ ρ
        @test DisorderKit.loo_from_inverse(q) ≈ ρ
        ρ = DisorderKit.direct_loo_residuals(mixed)
        @test all(<(1e-12), ρ[1:6]) && all(>(1), ρ[7:8])
        for ρs in (DisorderKit.prefix_loo_residuals(mixed), DisorderKit.loo_residuals_matrix(qr(mixed).R, 5))
            @test all(<(1e-12), ρs[1:6])
            @test ρs[7:8] ≈ ρ[7:8] rtol = 0.1
        end

        # Sparse prefix storage (checkpoints every 3 sites, the other prefixes replayed) gives the same states as dense
        ψ0 = DisorderKit.plus_state(Hs, fill(0.25, 4), 8)
        ψs = map((:dense, :sparse)) do storage
            alg = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = 8, maxiter = 3, convtol = 0.0, normalization = :partition,
                                                             src_prefix_storage = storage, src_checkpoint_interval = 3)
            first(DisorderKit.groundstate(ψ0, Hs, 0.05, alg))
        end
        words = DisorderKit.assessment_words(ψs[1].ps, 32; rng = Xoshiro(2))
        @test all(w -> fidelity(ψs..., w) > 1 - 1e-10, words)
    end

    @testset "normalized ITE" begin
        # Random transverse-field Ising chain against its exact free-fermion solution
        W = 0.8
        Js, hs, ps = [1.0, exp(-2W)], [1.0, exp(-2W)], fill(0.25, 4)
        Hs = DisorderKit.random_transverse_field_ising(Js, hs)
        Lr = 4
        alg = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = 8, order = 4, maxiter = 200, convtol = 1e-10)
        ψ, _, info = DisorderKit.groundstate(DisorderKit.plus_state(Hs, ps, Lr), Hs, 0.05, alg)
        ff = DisorderKit.sample_RTFIM(Lr, Js, hs; ps, n_samples = 10^5)
        @test ff.exact
        @test DisorderKit.energy_density(ψ, Hs) ≈ ff.E atol = 1e-5
        @test info.residual_max[end] < 1e-2   # normalization kept to ~1e-3 at cap 8
        @test length(info.warnings) == length(info.Es)
        # cap relative sizes (cross width, filter rank cap, sketch width cap) and explicit overrides
        @test DisorderKit.stage_sizes(alg, 16) == (16, 8, 32)
        @test DisorderKit.stage_sizes(DisorderKit.Groundstate_FiniteNormalizedITE(; cross_width = 32, filter_max_rank = 16,
                                                                                  src_oversampling = 10, src_sketch_cap = 40), 16) == (32, 16, 40)
        # U(1) Bose-Hubbard: the particle number stays exactly L
        @test sum(DisorderKit.expectation_value(ψu, n_u)) ≈ L atol = 1e-8
    end

    @testset "native vs dense conditional observables" begin
        # A U(1) state has an exact particle number: the projection of the dense path changes nothing
        for word in all_words(ψu)[1:5]
            @test DisorderKit.conditional_entanglement_entropy(ψu, word) ≈
                  DisorderKit.conditional_entanglement_entropy(ψu, word; charges = q_u) atol = 1e-10
            @test DisorderKit.conditional_expectation_value(ψu, word, n_u) ≈
                  DisorderKit.conditional_expectation_value(ψu, word, n_u; charges = q_u) atol = 1e-10
            @test DisorderKit.conditional_block_fluctuations(ψu, word, n_u, blocks) ≈
                  DisorderKit.conditional_block_fluctuations(ψu, word, n_u, blocks; charges = q_u) atol = 1e-10
        end
    end

    @testset "general sectors" begin
        # Fibonacci anyons (anyonic braiding, no dense representation): golden chain H = -Σ P_I(i, i+1)
        Lf = 6
        Hf = DisorderKit.golden_chain([1.0])
        P = space(Hf.Ds[1], 1)
        P_I = zeros(ComplexF64, P ⊗ P ← P ⊗ P)
        block(P_I, FibonacciAnyon(:I)) .= 1
        H = MPSKit.FiniteMPOHamiltonian(fill(P, Lf), ((i, i + 1) => -P_I for i in 1:Lf-1)...)
        ψr = MPSKit.FiniteMPS(randn, ComplexF64, Lf, P, Vect[FibonacciAnyon](:I => 3, :τ => 3))
        ψf = DisorderKit.FiniteDisorderMPS(ψr, Hf, [1.0])
        word = ones(Int, Lf)
        # state, energy and entanglement against MPSKit (planar contractions, quantum dimensions)
        @test DisorderKit.norm(ψf) ≈ 1 atol = 1e-12
        @test DisorderKit.energy(ψf, Hf) ≈ real(MPSKit.expectation_value(ψr, H)) atol = 1e-10
        @test DisorderKit.conditional_entanglement_entropy(ψf, word) ≈ [real(MPSKit.entropy(ψr, k)) for k in 1:Lf-1] atol = 1e-10
        @test DisorderKit.conditional_expectation_value(ψf, word, id(ComplexF64, P)) ≈ ones(Lf) atol = 1e-12
        # ground state against DMRG
        ψd, = MPSKit.find_groundstate(ψr, H, MPSKit.DMRG(; verbosity = 0, tol = 1e-12))
        alg = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = 8, order = 4, maxiter = 300, convtol = 1e-10)
        ψ, _, info = DisorderKit.groundstate(ψf, Hf, 0.1, alg)
        @test info.Es[end] ≈ real(MPSKit.expectation_value(ψd, H)) / Lf atol = 1e-8
        @test info.residual_max[end] < 1e-10      # one word: the filter normalizes exactly
        @test DisorderKit.conditional_entanglement_entropy(ψ, word) ≈ [real(MPSKit.entropy(ψd, k)) for k in 1:Lf-1] atol = 1e-4

        # SU(2) (non-abelian) with disorder: random antiferromagnetic Heisenberg chain H_w = -Σ J_{wᵢ} σᵢ·σᵢ₊₁ against
        # exact diagonalization of every word
        Ls, Js, ps = 4, [-1.0, -0.4], [0.5, 0.5]
        Ps = Rep[SU₂](1//2 => 1)
        h2 = zeros(ComplexF64, Ps ⊗ Ps ← Ps ⊗ Ps)
        block(h2, SU2Irrep(0)) .= -3                                       # σ·σ = 4 S·S
        block(h2, SU2Irrep(1)) .= 1
        Hsu = DisorderKit.disorder_hamiltonian(h2, Js)
        ψ0 = DisorderKit.FiniteDisorderMPS(MPSKit.FiniteMPS(randn, ComplexF64, Ls, Ps, Rep[SU₂](0 => 2, 1//2 => 2, 1 => 2)), Hsu, ps)
        alg = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = 16, order = 4, maxiter = 300, convtol = 1e-10)
        _, _, info = DisorderKit.groundstate(ψ0, Hsu, 0.05, alg)
        σ = [ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1]]
        E_ed = sum(Iterators.product(1:2, 1:2, 1:2)) do w
            Hw = sum(-Js[w[i]] * sum(site_op(s, i, 2, Ls) * site_op(s, i + 1, 2, Ls) for s in σ) for i in 1:Ls-1)
            prod(ps[collect(w)]) * eigmin(Hermitian(Hw))
        end
        @test info.Es[end] ≈ E_ed / Ls atol = 1e-8
    end
end
