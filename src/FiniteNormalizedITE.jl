# Groundstate of a FiniteDisorderMPS through disorder-normalized imaginary time evolution.
# Every step works on the separate layers A (state) and W (time evolution MPO), Us ψ is never formed:
# (1) compress the prior-weighted partition function √P(w) Z(w) of Us ψ with SRC (rank ≤ cap D_max),
# (2) construct a normalization filter f(w) ≈ |Z(w)|^(-1/2) from a nested cross of the compressed partition,
# (3) compress f ⊙ (Us ψ) with SRC in the prior-weighted joint metric from the layers A, W, f and round to the cap.
# Every conditional state ψ_w stays normalized, the tensors are not isometric.
# The cap of the partition, the filter and the state follows a stage schedule; the state is carried across stages.

# Product state |+x⟩ on every site and for every disorder sector, with the disorder sectors of site_sectors(Hs, ps, L)
function plus_state(Hs::DisorderMPOHam, ps::Vector{Float64}, L::Int)
    P = space(Hs.Ds[1], 1)
    if sectortype(P) === Trivial
        W = TensorMap(ComplexF64[1, 1]/sqrt(2), ℂ^1 ⊗ ℂ^2, ℂ^1)
    elseif P == Z2Space(0 => 1, 1 => 1)                        # X basis: |+⟩ is the even state, all bonds are even
        W = ones(ComplexF64, oneunit(P) ⊗ P ← oneunit(P))
    else
        throw(ArgumentError("plus_state needs spin-1/2 sites without symmetry or with Z₂ symmetry, not $P"))
    end
    site_ps, sectors = site_sectors(Hs, ps, L)
    return FiniteDisorderMPS([[W for _ in p] for p in site_ps], site_ps, sectors)
end

# Mott product state |f f … f⟩ (f = filling bosons on every site) for every disorder sector, for a particle number
# conserving Hs (random_bose_hubbard with symmetry = U1Irrep and the same filling): every site has charge 0, so all bonds
# are trivial and the state has exactly N = f L bosons
function mott_state(Hs::DisorderMPOHam, ps::Vector{Float64}, L::Int; filling::Integer = 1)
    P = space(Hs.Ds[1], 1)
    S = spacetype(P)
    nmax = dim(P) - 1
    0 <= filling <= nmax || throw(ArgumentError("filling $filling needs nmax ≥ filling, got nmax = $nmax"))
    pP = basis_order(P, [U1Irrep(n - filling) for n in 0:nmax])   # TensorKit basis order of |0⟩, …, |nmax⟩
    v = zeros(ComplexF64, nmax + 1)
    v[filling + 1] = 1
    W = TensorMap(reshape(v[pP], 1, nmax + 1, 1), oneunit(S) ⊗ P ← oneunit(S))
    site_ps, sectors = site_sectors(Hs, ps, L)
    return FiniteDisorderMPS([[W for _ in p] for p in site_ps], site_ps, sectors)
end

# Bond sizes of ψ (bond_dim: the dimension, or the number of multiplets for anyonic sectors)
bond_dimensions(ψ::FiniteDisorderMPS) = [bond_dim(space(ψ[i,1], 3)) for i in 1:length(ψ)-1]

struct Groundstate_FiniteNormalizedITE <: AbstractAlgorithm
    maxD::Vector{Pair{Int, Int}}    # stage schedule (number of steps => cap D_max), the last cap is kept afterwards
    order::Int
    normalization::Symbol           # :direct (Z(w) queried per word) or :partition (compress first), see normalization_filter
    partition_rtol::Float64
    cross_width_ratio::Float64      # cross width round(ratio D_max), unless cross_width is given
    cross_width::Union{Nothing, Int}
    cross_cycles::Int
    filter_rank_ratio::Float64      # filter rank cap round(ratio D_max), unless filter_max_rank is given
    filter_max_rank::Union{Nothing, Int}
    filter_tail_tol::Float64
    src_rtol::Float64
    src_sketch_ratio::Float64       # state sketch width per cut ≤ min(src_sketch_cap, round(ratio D_max) + src_oversampling)
    src_oversampling::Int
    src_sketch_cap::Int
    src_rank_threshold::Float64
    src_sketch_strategy::Symbol     # :incremental (updated QR of the sketch) or :recompute, see run_src
    src_loo_strategy::Symbol        # leave-one-out residuals of deficient sketches: :prefix, :direct or :leverage
    src_prefix_storage::Symbol      # :dense or :sparse (checkpoints every src_checkpoint_interval sites)
    src_checkpoint_interval::Int
    round_tol::Float64
    mpo_compress_tol::Float64       # relative SVD cutoff of the time evolution MPO bonds (0: uncompressed)
    n_assess::Int
    post_warn::Float64
    seed::Int
    convtol::Float64
    maxiter::Int
    verbosity::Int
    timer_output::TimerOutput
    finalizer::Finalizer
    checkpoint_file::Union{Nothing, String}   # save_state of ψ every checkpoint_every steps and at the end (nothing: none)
    checkpoint_every::Int

    # maxD: a single cap, or a stage schedule such as [100 => 8, 200 => 16, 200 => 32]
    function Groundstate_FiniteNormalizedITE(; maxD::Union{Int, Vector{Pair{Int, Int}}} = 16, order::Int = 4,
                                             normalization::Symbol = :direct, partition_rtol::Float64 = 1e-10,
                                             cross_width_ratio::Real = 1.0, cross_width::Union{Nothing, Int} = nothing, cross_cycles::Int = 2,
                                             filter_rank_ratio::Real = 0.5, filter_max_rank::Union{Nothing, Int} = nothing,
                                             filter_tail_tol::Float64 = 1e-4, src_rtol::Float64 = 1e-11, src_sketch_ratio::Real = 2.0,
                                             src_oversampling::Int = 0, src_sketch_cap::Int = typemax(Int),
                                             src_rank_threshold::Float64 = 1e-13, src_sketch_strategy::Symbol = :incremental,
                                             src_loo_strategy::Symbol = :prefix, src_prefix_storage::Symbol = :dense,
                                             src_checkpoint_interval::Int = 16, round_tol::Float64 = 1e-10, mpo_compress_tol::Float64 = 1e-12, n_assess::Int = 128,
                                             post_warn::Float64 = 1e-3, seed::Int = 20266001, convtol::Float64 = 1e-8, maxiter::Int = 100,
                                             verbosity::Int = 0, timer_output::TimerOutput = TimerOutput(),
                                             finalizer::Finalizer = Finalizer(Float64, energy_density),
                                             checkpoint_file::Union{Nothing, String} = nothing, checkpoint_every::Int = 10)
        checkpoint_every >= 1 || throw(ArgumentError("checkpoint_every should be positive"))
        schedule = maxD isa Int ? [1 => maxD] : maxD
        (!isempty(schedule) && all(s -> s.first >= 1 && s.second >= 1, schedule)) || throw(ArgumentError("invalid cap schedule"))
        normalization in (:direct, :partition) || throw(ArgumentError("normalization should be :direct or :partition"))
        all(>(0), (cross_width_ratio, filter_rank_ratio, src_sketch_ratio)) || throw(ArgumentError("cap ratios should be positive"))
        return new(schedule, order, normalization, partition_rtol, cross_width_ratio, cross_width, cross_cycles, filter_rank_ratio,
                   filter_max_rank, filter_tail_tol, src_rtol, src_sketch_ratio, src_oversampling, src_sketch_cap, src_rank_threshold, src_sketch_strategy,
                   src_loo_strategy, src_prefix_storage, src_checkpoint_interval, round_tol, mpo_compress_tol, n_assess, post_warn, seed, convtol, maxiter, verbosity, timer_output, finalizer,
                   checkpoint_file, checkpoint_every)
    end
end

# Cap of step ix according to the stage schedule
function cap_at(alg::Groundstate_FiniteNormalizedITE, ix::Int)
    last = 0
    for (steps, cap) in alg.maxD
        last += steps
        ix <= last && return cap
    end
    return alg.maxD[end].second
end

# Cap dependent sizes of a stage with cap D_max (disorder_itebd production: cross width D_max, filter rank D_max/2, sketch
# width 2 D_max, rounding to D_max): (cross width, filter rank cap, state sketch width cap), each at least 1 (2 for the sketch)
function stage_sizes(alg::Groundstate_FiniteNormalizedITE, cap::Int)
    width = something(alg.cross_width, max(1, round(Int, alg.cross_width_ratio * cap)))
    filter_rank = something(alg.filter_max_rank, max(1, round(Int, alg.filter_rank_ratio * cap)))
    sketch = max(2, min(alg.src_sketch_cap, round(Int, alg.src_sketch_ratio * cap) + alg.src_oversampling))
    return width, filter_rank, sketch
end

# Per step diagnostics of Groundstate_FiniteNormalizedITE
struct FiniteNormalizedITEInfo
    Es::Vector{Float64}                     # energy density
    ϵsconv::Vector{Float64}                 # |ΔE|/dτ
    caps::Vector{Int}                       # cap of the step
    partition_ranks::Vector{Vector{Int}}    # bond dimensions of the compressed partition function (empty for :direct)
    partition_met::Vector{Bool}             # every partition cut met partition_rtol (true for :direct)
    cross_max_phase::Vector{Float64}        # maximal |arg Z(w)| of the queried partition entries
    cross_negative_real::Vector{Int}        # number of queried partition entries with Re Z(w) < 0
    cross_large_phase::Vector{Int}          # number of queried partition entries with |arg Z(w)| > π/2
    filter_ranks::Vector{Vector{Int}}       # bond dimensions of the filter
    filter_met::Vector{Bool}                # every filter cut met filter_tail_tol
    src_ranks::Vector{Vector{Int}}          # bond dimensions after SRC, before rounding
    src_cap_unmet::Vector{Int}              # number of cuts where the sketch cap was reached without meeting src_rtol
    bond_dimensions::Vector{Vector{Int}}    # bond dimensions of ψ after rounding
    rounding_errors::Vector{Float64}        # relative rounding error
    rounding_met::Vector{Bool}              # rounding error ≤ round_tol (false when the cap truncates)
    residual_rms::Vector{Float64}           # RMS of log|Z(w)| of ψ over the assessment words
    residual_max::Vector{Float64}           # maximal |log|Z(w)|| of ψ over the assessment words
    warnings::Vector{Vector{Symbol}}        # nonfatal warnings of the step (step_warnings)
end

FiniteNormalizedITEInfo() = FiniteNormalizedITEInfo(Float64[], Float64[], Int[], Vector{Int}[], Bool[], Float64[], Int[], Int[],
                                                    Vector{Int}[], Bool[], Vector{Int}[], Int[], Vector{Int}[], Float64[], Bool[],
                                                    Float64[], Float64[], Vector{Symbol}[])

# Nonfatal warnings of one step (as the disorder_itebd production runner records them):
#   :partition_target_unmet     a partition cut missed partition_rtol (:partition only)
#   :cross_large_phase          a queried Z(w) had |arg Z(w)| > π/2 (the cross uses |Z|)
#   :filter_tail_target_unmet   a filter cut missed filter_tail_tol at the filter rank cap
#   :physical_target_unmet      a state cut reached the sketch cap without meeting src_rtol
#   :rounding_target_unmet      the rounding to D_max exceeded round_tol
#   :post_invalid_residuals     a nonfinite normalization residual
#   :post_residual_above_warn   max |log Z(w)| of the new state above post_warn
function step_warnings(partition_met, finfo, src, residuals, post_warn)
    w = Symbol[]
    partition_met || push!(w, :partition_target_unmet)
    finfo.cross.large_phase > 0 && push!(w, :cross_large_phase)
    finfo.filter_met || push!(w, :filter_tail_target_unmet)
    src.cap_unmet > 0 && push!(w, :physical_target_unmet)
    src.rounding_met || push!(w, :rounding_target_unmet)
    all(isfinite, residuals) || push!(w, :post_invalid_residuals)
    maximum(abs, residuals) > post_warn && push!(w, :post_residual_above_warn)
    return w
end

# Assessment words: every word if there are at most n of them, otherwise n words drawn from the disorder distribution,
# ps[i] the distribution of site i
function assessment_words(ps::Vector{<:Vector{<:Real}}, n::Int; rng::AbstractRNG = Random.default_rng())
    if prod(float.(length.(ps))) <= n
        return [collect(w) for w in vec(collect(Iterators.product(eachindex.(ps)...)))]
    end
    return [sample_word(rng, ps) for _ in 1:n]
end

function groundstate(ψ0::FiniteDisorderMPS, Hs::DisorderMPOHam, dτ::Float64, alg::Groundstate_FiniteNormalizedITE)
    data = Vector{alg.finalizer.E}()
    info = FiniteNormalizedITEInfo()
    L = length(ψ0)
    to = alg.timer_output

    @timeit to "construct_time_evolution_operator" Us = time_evolution_MPO(Hs, dτ, ψ0.sectors; N = alg.order, compress_tol = alg.mpo_compress_tol)

    ψ = ψ0
    widths, previous_cap = nothing, nothing
    ix = 0
    ϵ_conv = 1.0
    @timeit to "energy_density" Eprev = energy_density(ψ, Hs)
    while (ϵ_conv > alg.convtol) && (ix+1 <= alg.maxiter)
        ix += 1
        cap = cap_at(alg, ix)
        width, filter_rank, sketch_cap = stage_sizes(alg, cap)
        (alg.verbosity > 0) && (@info "Iteration $ix, cap = $cap")
        # Independent random streams for every role and step
        rng(role) = Xoshiro(hash((alg.seed, L, ix, role)))

        if alg.normalization === :partition
            (alg.verbosity > 0) && (@info(crayon"cyan"("Partition function")))
            @timeit to "src_partition" Z, zinfo = src_partition(ψ, Us; max_rank = cap, rtol = alg.partition_rtol, rank_threshold = alg.src_rank_threshold, sketch_strategy = alg.src_sketch_strategy, loo_strategy = alg.src_loo_strategy, prefix_storage = alg.src_prefix_storage, checkpoint_interval = alg.src_checkpoint_interval, rng = rng(:partition), to = to)
            (alg.verbosity > 1) && (@info(crayon"cyan"("Partition bond dimensions = $(bond_dimensions(Z)), target met = $(zinfo.target_met)")))
            partition_ranks, partition_met = bond_dimensions(Z), zinfo.target_met
            ev = PartitionEvaluator(Z)
        else
            partition_ranks, partition_met = Int[], true
            ev = DirectEvaluator(ψ, Us)
        end

        (alg.verbosity > 0) && (@info(crayon"cyan"("Normalization filter")))
        @timeit to "normalization_filter" F, finfo = normalization_filter(ev; width = width, cycles = alg.cross_cycles, max_rank = filter_rank, tail_tol = alg.filter_tail_tol, rng = rng(:cross), to = to)
        (alg.verbosity > 1) && (@info(crayon"cyan"("Filter bond dimensions = $(finfo.filter_ranks), tail tolerance met = $(finfo.filter_met), max |arg Z| = $(finfo.cross.max_phase)")))

        (alg.verbosity > 0) && (@info(crayon"magenta"("Compress")))
        # Warm start from the previous sketch widths only within a stage
        previous_widths = (cap == previous_cap) ? widths : nothing
        @timeit to "src_compress" ψ, src = src_compress(ψ, Us, F; maxD = cap, rtol = alg.src_rtol, sketch_cap = sketch_cap, rank_threshold = alg.src_rank_threshold, round_tol = alg.round_tol, previous_widths = previous_widths, sketch_strategy = alg.src_sketch_strategy, loo_strategy = alg.src_loo_strategy, prefix_storage = alg.src_prefix_storage, checkpoint_interval = alg.src_checkpoint_interval, rng = rng(:physical), to = to)
        widths, previous_cap = src.sketch_widths, cap
        (alg.verbosity > 1) && (@info(crayon"magenta"("Bond dimensions: before rounding = $(src.pre_round_ranks), after rounding = $(bond_dimensions(ψ)), rounding error = $(src.rounding_error)")))

        @timeit to "assess_normalization" residuals = normalization_residuals(ψ, assessment_words(ψ.ps, alg.n_assess; rng = rng(:post)))
        rms, rmax = sqrt(mean(abs2, residuals)), maximum(abs, residuals)
        (alg.verbosity > 1) && (@info(crayon"magenta"("Normalization residuals: rms = $(rms), max = $(rmax)")))
        (rmax > alg.post_warn) && (@warn "Step $ix: maximal normalization residual $(rmax) exceeds $(alg.post_warn)")
        warnings = step_warnings(partition_met, finfo, src, residuals, alg.post_warn)
        (alg.verbosity > 1 && !isempty(warnings)) && (@info(crayon"yellow"("Warnings: $(warnings)")))

        @timeit to "energy_density" E = energy_density(ψ, Hs)
        ϵ_conv = abs(Eprev - E)/dτ
        Eprev = E
        (alg.verbosity > 0) && (@info(crayon"light_blue"("Convergence error: (E, dE) = ($(E), $(ϵ_conv))")))

        push!(info.Es, E)
        push!(info.ϵsconv, ϵ_conv)
        push!(info.caps, cap)
        push!(info.partition_ranks, partition_ranks)
        push!(info.partition_met, partition_met)
        push!(info.cross_max_phase, finfo.cross.max_phase)
        push!(info.cross_negative_real, finfo.cross.negative_real)
        push!(info.cross_large_phase, finfo.cross.large_phase)
        push!(info.filter_ranks, finfo.filter_ranks)
        push!(info.filter_met, finfo.filter_met)
        push!(info.src_ranks, src.pre_round_ranks)
        push!(info.src_cap_unmet, src.cap_unmet)
        push!(info.bond_dimensions, bond_dimensions(ψ))
        push!(info.rounding_errors, src.rounding_error)
        push!(info.rounding_met, src.rounding_met)
        push!(info.residual_rms, rms)
        push!(info.residual_max, rmax)
        push!(info.warnings, warnings)

        (alg.verbosity > 0) && (@info(crayon"cyan"("Finalize")))
        @timeit to "finalizer" push!(data, alg.finalizer.f!(ψ, Hs))
        last = ϵ_conv <= alg.convtol || ix + 1 > alg.maxiter
        @timeit to "checkpoint" write_checkpoint(alg.checkpoint_file, alg.checkpoint_every, ψ, ix, last; E, dτ, cap)
    end
    return ψ, data, info
end

# Dense layers of the state and the filter with the sector as last index: A[a, t, b, u], f[x, y, u]
_stack(Ts) = cat([ComplexF64.(convert(Array, T)) for T in Ts]...; dims = numind(first(Ts))+1)
_dense_layers(ψ::FiniteDisorderMPS) = [_stack(ψ[i]) for i in 1:length(ψ)]
_dense_layers(F::FiniteDisorderFilter) = [_stack(F[i]) for i in 1:length(F)]

# Raw energy density of the filtered state, Σ_w P(w) f(w)² ⟨ψ_w|H_w|ψ_w⟩ / L, and its norm Σ_w P(w) f(w)² Z(w),
# contracted with the layers A, f and H kept separate. The energy is not divided by the norm.
# The coupling of bond (i, i+1) is set by the sector of site i, as in energy.
function filter_normalized_energy_density(ψ::FiniteDisorderMPS, Hs::DisorderMPOHam, F::FiniteDisorderFilter)
    dense_supported(ψ[1, 1]) || throw(ArgumentError("filter_normalized_energy_density uses dense arrays: not available for $(sectortype(ψ[1, 1])) sectors"))
    L = length(ψ)
    Hc = outgoing_coupling(Hs)
    A = _dense_layers(ψ)
    f = _dense_layers(F)
    D = [ComplexF64.(convert(Array, x)) for x in Hc.Ds]     # D[out, in]
    Lop = [ComplexF64.(convert(Array, x)) for x in Hc.Ls]   # L[out, in, v], left site of a bond term
    Rop = ComplexF64.(convert(Array, Hc.Rs[1]))             # R[v, out, in], right site of a bond term
    nv = size(Rop, 1)

    # Transfer of a layered environment l[a, x, c, z] (ket A, ket f, bra A, bra f), ket A possibly with an operator applied
    transfer(l, Ak, fu, Au) = @tensor out[b, y, d, w] := (((l[a, x, c, z] * Ak[a, s, b]) * fu[x, y]) * conj(Au[c, s, d])) * conj(fu[z, w])
    transfer_open(l, LA, fu, Au) = @tensor out[b, y, d, w, v] := (((l[a, x, c, z] * LA[a, s, b, v]) * fu[x, y]) * conj(Au[c, s, d])) * conj(fu[z, w])
    transfer_close(l, RA, fu, Au) = @tensor out[b, y, d, w] := (((l[a, x, c, z, v] * RA[v, a, s, b]) * fu[x, y]) * conj(Au[c, s, d])) * conj(fu[z, w])

    lN = ones(ComplexF64, 1, 1, 1, 1)
    lE = zeros(ComplexF64, 1, 1, 1, 1)
    lO = zeros(ComplexF64, 1, 1, 1, 1, nv)                  # environment with an open bond term
    log_scale = 2*F.log_scale
    for i in 1:L
        nb, ny = size(A[i], 3), size(f[i], 2)
        N′, E′, O′ = zeros(ComplexF64, nb, ny, nb, ny), zeros(ComplexF64, nb, ny, nb, ny), zeros(ComplexF64, nb, ny, nb, ny, nv)
        for (u, p) in enumerate(ψ.ps[i])
            Au, fu = A[i][:, :, :, u], f[i][:, :, u]
            Du, Lu = D[ψ.sectors[i][u]], Lop[ψ.sectors[i][u]]   # terms of the Hamiltonian sector of sector u on site i
            @tensor DA[a, s, b] := Du[s, t] * Au[a, t, b]
            N′ .+= p .* transfer(lN, Au, fu, Au)
            E′ .+= p .* (transfer(lE, Au, fu, Au) .+ transfer(lN, DA, fu, Au))
            if i > 1
                @tensor RA[v, a, s, b] := Rop[v, s, t] * Au[a, t, b]
                E′ .+= p .* transfer_close(lO, RA, fu, Au)
            end
            if i < L
                @tensor LA[a, s, b, v] := Lu[s, t, v] * Au[a, t, b]
                O′ .+= p .* transfer_open(lN, LA, fu, Au)
            end
        end
        m = max(maximum(abs, N′), maximum(abs, E′), maximum(abs, O′))
        (isfinite(m) && m > 0) || throw(DomainError(m, "unusable filtered environment at site $i"))
        lN, lE, lO = N′ ./ m, E′ ./ m, O′ ./ m
        log_scale += log(m)
    end
    E, N = only(lE)*exp(log_scale), only(lN)*exp(log_scale)
    abs(imag(E)) <= 1e-8*max(abs(E), 1.0) || @warn("Energy has imaginary part: E = $E")
    return real(E)/L, real(N)
end

# Finite028 post-processing: an additional normalization filter of ψ (cross of Z(w), queried directly or from a partition
# SRC with rank cap max_rank, see normalization_filter), then the raw filter-normalized energy density. Returns (E/L, norm, filter info)
function filter_normalized_energy_density(ψ::FiniteDisorderMPS, Hs::DisorderMPOHam; max_rank::Int = max(2, maximum(bond_dimensions(ψ); init = 1)),
                                          normalization::Symbol = :direct, partition_rtol::Real = 1e-10, width::Int = 32,
                                          cycles::Int = 2, tail_tol::Real = 1e-8, rng::AbstractRNG = Xoshiro(20262803),
                                          to::TimerOutput = TimerOutput())
    F, finfo = normalization_filter(ψ; normalization = normalization, max_rank = max_rank, partition_rtol = partition_rtol, width = width, cycles = cycles,
                                    tail_tol = tail_tol, rng = rng, to = to)
    E, N = filter_normalized_energy_density(ψ, Hs, F)
    return E, N, finfo
end
