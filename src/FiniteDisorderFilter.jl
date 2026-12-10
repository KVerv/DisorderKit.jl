# Disorder normalization filter of a FiniteDisorderMPS.
# For every disorder word w = (w₁…w_L) the state defines a conditional state ψ_w with norm Z(w) = ⟨ψ_w|ψ_w⟩.
# The filter is a scalar disorder MPS f(w) ≈ |Z(w)|^(-1/2), such that f ⊙ ψ has Z(w) = 1 for every word.
# A nested QR-pivoted cross samples Z(w), either directly per word from the separate state and evolution layers (the
# default), or compress first: √P(w) Z(w) is compressed with SRC (FiniteSRC.jl) and the cross samples the cheap
# compressed partition. The step numbers refer to the filter
# chapter of docs/FiniteNormalizedITE:
#   The filter object       FiniteDisorderFilter, F * ψ, filter_log_amplitude
#   Conditional norms       log Z(w) of a FiniteDisorderMPS word by word, the end-to-end normalization check
#   Step 0                  the input: the compressed partition, sliced into one matrix per site and sector, and the
#                           cross evaluator interface through which the cross queries Z(w)
#   Step 1                  families of partial words and the cross targets power·log|Z(w)| (power = -½ for the filter)
#   Step 2                  pivot selection by a column-pivoted QR
#   Step 3                  the nested cross: alternating prefix and suffix sweeps, cut and site blocks
#   Step 4                  reconstruction of the filter cores from the blocks (CUR)
#   Step 5                  entry points
#
# Dimensions (docs, table "Dimensions and symbols"): q number of disorder sectors (labels p = 1..q), D_{Z,i} bond of the
# compressed partition, D_{f,i} bond of the filter (the filter ranks), both capped by D_max = max_rank.
# Conventions:
#   G_i[p] : ℂ^{D_{Z,i-1}} ← ℂ^{D_{Z,i}}       matrix of site i, sector p of the compressed partition
#   prefix family C : ℂ^{|I|} ← ℂ^{D_{Z,i}}    one row per partial word on sites 1..i (like the SRC prefix sketches)
#   suffix family R : ℂ^{D_{Z,i}} ← ℂ^{|J|}    one column per partial word on sites i+1..L
#   filter core F_i[p] : ℂ^{D_{f,i-1}} ← ℂ^{D_{f,i}}
# Magnitude policy: the phase of every queried Z(w) is recorded, then -½ log|Z(w)| is used; only zero or nonfinite
# queries fail.

#==========================================================================================
 The filter object
==========================================================================================#

# Filter: opp[i][p] is a matrix ℂ^{D_{f,i-1}} ← ℂ^{D_{f,i}} at site i for disorder sector p, representing
# f(w) = exp(log_scale) * opp[1][w₁] ⋯ opp[L][w_L]
struct FiniteDisorderFilter{T<:AbstractBondTensor}
    opp::Vector{Vector{T}}
    log_scale::Float64
end

Adapt.adapt_structure(to, F::FiniteDisorderFilter) = FiniteDisorderFilter([[Adapt.adapt(to, f) for f in o] for o in F.opp], F.log_scale)
on_storage_of(like::AbstractTensorMap, F::FiniteDisorderFilter) =
    FiniteDisorderFilter([[on_storage_of(like, f) for f in o] for o in F.opp], F.log_scale)

Base.getindex(F::FiniteDisorderFilter, i::Int) = F.opp[i]
Base.getindex(F::FiniteDisorderFilter, i::Int, p::Int) = F.opp[i][p]
Base.length(F::FiniteDisorderFilter) = length(F.opp)
bond_dimensions(F::FiniteDisorderFilter) = [bond_dim(space(F[i,1], 2)) for i in 1:length(F)-1]

# Multiply every conditional state ψ_w with f(w): the bonds of ψ and F are fused (filter layer below the state, so that
# the contraction is planar), the scale is spread over the sites
function Base.:*(F::FiniteDisorderFilter, ψ::FiniteDisorderMPS)
    (length(ψ) == length(F)) || throw(ArgumentError("F should have the same length as ψ"))
    factor = exp(F.log_scale/length(ψ))
    opp = map(1:length(ψ)) do i
        map(enumerate(ψ[i])) do (p, W)
            f = F[i, p]
            isol = isomorphism(ComplexF64, fuse(space(f, 1), space(W, 1)), space(f, 1) ⊗ space(W, 1))
            isor = isomorphism(ComplexF64, fuse(space(f, 2)', space(W, 3)'), space(f, 2)' ⊗ space(W, 3)')
            @plansor Wnew[-1 -2; -4] := factor * isol[-1; 2 1] * W[1 -2; 4] * f[2; 5] * conj(isor[-4; 5 4])
        end
    end
    return FiniteDisorderMPS(opp, ψ.ps, ψ.sectors)
end

# (f(w)/|f(w)|, log|f(w)|) of the filter for word w: a row vector v: ℂ^1 ← ℂ^r swept through the sites, rescaled to
# max |entry| 1 ((0, -Inf) if it vanishes)
function filter_log_value(F::FiniteDisorderFilter, word::AbstractVector{Int})
    E = trivial_space(F[1, 1], 1)
    v = ones(ComplexF64, E ← E)
    logv = F.log_scale
    for (i, p) in enumerate(word)
        v = v * F[i, p]
        m = LinearAlgebra.norm(v, Inf)
        m == 0 && return zero(ComplexF64), -Inf
        v = v / m
        logv += log(m)
    end
    t = ComplexF64(tr(v))
    t == 0 && return zero(ComplexF64), -Inf
    return t / abs(t), log(abs(t)) + logv
end

# log|f(w)| of the filter for word w
filter_log_amplitude(F::FiniteDisorderFilter, word::AbstractVector{Int}) = last(filter_log_value(F, word))

# f(w) itself (a FiniteDisorderFilter is any scalar disorder MPS, e.g. also the residual energy of the implicit ITE)
function scalar_value(F::FiniteDisorderFilter, word::AbstractVector{Int})
    d, l = filter_log_value(F, word)
    return l == -Inf ? zero(ComplexF64) : d * exp(l)
end

#==========================================================================================
 Conditional norms: log Z(w) of a FiniteDisorderMPS, word by word
==========================================================================================#

# Scaled norm environment (E, log) of one word: the true environment is exp(log) E.
# Left environments E[bra; ket] contain the sites left of a bond, right environments E[ket; bra] the sites right of it.
_boundary_environment(V) = (id(ComplexF64, V), 0.0)

# Grow an environment by one site with MPS tensor A[a s; b], rescaled to max |entry| 1. A zero environment stays zero
function _advance(env::Tuple{AbstractTensorMap, Float64}, A::AbstractTensorMap; right::Bool = false)
    E, logE = env
    if right
        @plansor E′[-1; -2] := A[-1 3; 1] * conj(A[-2 3; 2]) * E[1; 2]
    else
        @plansor E′[-2; -1] := A[1 3; -1] * conj(A[2 3; -2]) * E[2; 1]
    end
    m = LinearAlgebra.norm(E′, Inf)
    (m == 0 || logE == -Inf) && return E′, -Inf
    return E′ / m, logE + log(m)
end

# log|Z(w)| of the conditional state of word w
function conditional_log_norm(ψ::FiniteDisorderMPS, word::AbstractVector{Int})
    env = _boundary_environment(space(ψ[1, 1], 1))
    for (i, p) in enumerate(word)
        env = _advance(env, ψ[i, p])
    end
    E, logE = env
    return log(abs(tr(E))) + logE
end

# Normalization residuals log|Z(w)| (+ 2 log|f(w)| if a filter is given) for a list of words; zero when normalized.
# The words are independent and evaluated on all Julia threads
function normalization_residuals(ψ::FiniteDisorderMPS, words; F::Union{Nothing, FiniteDisorderFilter} = nothing)
    words = collect(words)
    residuals = Vector{Float64}(undef, length(words))
    Threads.@threads for n in eachindex(words)
        r = conditional_log_norm(ψ, words[n])
        residuals[n] = isnothing(F) ? r : r + 2*filter_log_amplitude(F, words[n])
    end
    return residuals
end

#==========================================================================================
 Step 0: the input, the compressed partition
==========================================================================================#

# Compressed partition function: exp(log_scale) * cores[1][:, w₁, :] ⋯ cores[L][:, w_L, :] = √P(w) Z(w),
# with MPS cores c: ℂ^{D_{Z,i-1}} ⊗ (ℂ^{q_i})' ← ℂ^{D_{Z,i}} (sector u in the middle), ps[i] the probabilities of the q_i
# sectors of site i
struct ScalarPartition{T<:AbstractTensorMap}
    cores::Vector{T}
    log_scale::Float64
    ps::Vector{Vector{Float64}}
end

Base.length(Z::ScalarPartition) = length(Z.cores)
bond_dimensions(Z::ScalarPartition) = [bond_dim(space(c, 3)) for c in Z.cores[1:end-1]]

# Value exp(log_scale) cores[1][:, w₁, :] ⋯ cores[L][:, w_L, :] of a scalar tensor train at the word w (0 if it vanishes)
function scalar_value(Z::ScalarPartition, word::AbstractVector{Int})
    v, logv = nothing, Z.log_scale
    for (i, p) in enumerate(word)
        c = Z.cores[i]
        e = basis_ket(spacetype(c), length(Z.ps[i]), p)
        @plansor g[r; s] := c[r x; s] * e[x]
        v = isnothing(v) ? g : v * g
        m = LinearAlgebra.norm(v, Inf)
        m == 0 && return zero(ComplexF64)
        v, logv = v / m, logv + log(m)
    end
    return ComplexF64(only(dense_block(v))) * exp(logv)
end

# Sector matrices G[i][p]: ℂ^{D_{Z,i-1}} ← ℂ^{D_{Z,i}} of the partition, every site divided by its largest entry.
# Returns (G, λ) with √P(w) Z(w) = exp(λ) G[1][w₁] ⋯ G[L][w_L]
function sector_matrices(Z::ScalarPartition)
    λ = Z.log_scale
    G = map(enumerate(Z.cores)) do (i, c)
        q = length(Z.ps[i])
        map(1:q) do p
            e = basis_ket(spacetype(c), q, p)   # basis ket of sector p
            @plansor g[r; q] := c[r x; q] * e[x]
        end
    end
    for (i, Gi) in enumerate(G)
        m = maximum(g -> LinearAlgebra.norm(g, Inf), Gi)
        (isfinite(m) && m > 0) || throw(DomainError(m, "unusable partition core at site $i"))
        G[i] = Gi ./ m
        λ += log(m)
    end
    return G, λ
end

# The unweighted scalar train w ↦ Z(w)/√P(w) of a weighted one (√P divided out per site and sector), as a
# FiniteDisorderFilter
function unweighted_train(Z::ScalarPartition)
    G, λ = sector_matrices(Z)
    return FiniteDisorderFilter([[complex(g) / sqrt(Z.ps[i][p]) for (p, g) in enumerate(Gi)] for (i, Gi) in enumerate(G)], λ)
end

# Cross evaluators: the nested cross (Step 3) only sees partial words through an evaluator ev, with the interface
#   length(ev)                          number of sites L
#   num_labels(ev, i)                   number of disorder sectors q_i of site i
#   filter_spacetype(ev)                space type S of the filter (trivial sectors of S)
#   boundary_family(ev, :left|:right)   family of the empty word on either boundary
#   extend_prefix(ev, fam, i)           all one-site extensions (prefix, p) of the prefixes on site i, sectors outermost
#   extend_suffix(ev, fam, i)           all one-site extensions (p, suffix) of the suffixes on site i, sectors outermost
#   select_prefixes(fam, idx), select_suffixes(fam, idx)
#   log_abs_partition(ev, C, R, diag)   log|Z(w)| for every pair (prefix a, suffix b), w = C[a] ⊕ R[b], recording phases
# The cross targets are power·log|Z(w)| (power = -½ for the normalization filter |Z|^(-1/2)).
abstract type CrossEvaluator end

# Evaluator of a compressed partition √P(w) Z(w): sector matrices G (Step 0), their common log scale λ and
# h[i][p] = ½ log p of every label, which removes the prior from the queries
struct PartitionEvaluator{T<:AbstractTensorMap} <: CrossEvaluator
    G::Vector{Vector{T}}
    λ::Float64
    h::Vector{Vector{Float64}}
    S::Type{<:ElementarySpace}
end

function PartitionEvaluator(Z::ScalarPartition)
    G, λ = sector_matrices(Z)
    return PartitionEvaluator(G, λ, [0.5 .* log.(p) for p in Z.ps], spacetype(Z.cores[1]))
end

Base.length(ev::PartitionEvaluator) = length(ev.G)
num_labels(ev::PartitionEvaluator, i::Int) = length(ev.G[i])
filter_spacetype(ev::PartitionEvaluator) = ev.S

# Direct evaluator: Z(w) = ⟨W_w ψ_w|W_w ψ_w⟩ queried exactly from the four layers A, W, W̄, Ā (the partition source of
# FiniteSRC.jl, unweighted: g = 1), without compressing the partition first. A prefix family holds the left
# environments of its partial words as rows C: ℂ^{|I|} ← V_{i+1}, a suffix family the right environments as columns
# R: V_{i+1} ← ℂ^{|J|}, with V_i = a ⊗ h ⊗ h' ⊗ a' the composite bond of the layers; a join is the product C R.
# λ = 2 Σ log(layer scales) (ket and bra), S the space type of ψ
struct DirectEvaluator{P} <: CrossEvaluator
    source::P
    λ::Float64
    S::Type{<:ElementarySpace}
end

function DirectEvaluator(ψ::FiniteDisorderMPS, Ws::Vector{<:Vector{<:AbstractMPOTensor}})
    A, la = rescale_layers(ψ.opp)
    W, lw = rescale_layers(Ws)
    P = PartitionSource(A, W, [ones(length(p)) for p in ψ.ps])
    return DirectEvaluator(P, 2 * (la + lw), spacetype(ψ[1, 1]))
end
DirectEvaluator(ψ::FiniteDisorderMPS, Us::FiniteDisorderMPO) = DirectEvaluator(ψ, Us.opp)
DirectEvaluator(ψ::FiniteDisorderMPS) = DirectEvaluator(ψ, identity_layers(ψ))   # Z(w) of ψ itself

Base.length(ev::DirectEvaluator) = length(ev.source)
num_labels(ev::DirectEvaluator, i::Int) = length(ev.source.g[i])
filter_spacetype(ev::DirectEvaluator) = ev.S

#==========================================================================================
 Step 1: families of partial words and the cross targets
==========================================================================================#

# A family of partial words as one matrix M: rows ℂ^{|I|} ← ℂ^{D_{Z,i}} (prefixes, sites 1..i) or columns ℂ^{D_{Z,i}} ← ℂ^{|J|}
# (suffixes, sites i+1..L), with per word the log scale of its row/column and ½ Σ log p of its labels
struct WordFamily{T<:AbstractTensorMap}
    M::T
    logs::Vector{Float64}
    halflogp::Vector{Float64}
end

family_size(fam::WordFamily) = length(fam.logs)

# The empty word, on both boundaries (trivial sector spaces of the space type S)
empty_family(S::Type{<:ElementarySpace} = ComplexSpace) =
    WordFamily(ones(ComplexF64, trivial_space(S, 1) ← trivial_space(S, 1)), [0.0], [0.0])

# Rescale factors of rows with largest entry s: only finite nonzero rows are rescaled (zero rows stay zero and fail
# only when queried)
_safe_scales(s) = [(x > 0 && isfinite(x)) ? x : 1.0 for x in s]

# Stack the one-site extensions Ms[p] (rows of the prefixes extended by label p) of a prefix family, sectors outermost,
# every row rescaled to max |entry| 1
function stack_prefixes(fam::WordFamily, Ms::Vector, halflogp::Vector{Float64})
    M = reduce(catcodomain, Ms)
    s = _safe_scales(row_scales(M))
    M = DiagonalTensorMap(1 ./ s, codomain(M)[1]) * M
    return WordFamily(M, repeat(fam.logs, length(Ms)) .+ log.(s), reduce(vcat, [fam.halflogp .+ h for h in halflogp]))
end

# Stack the one-site extensions Ms[p] (columns of the suffixes extended by label p) of a suffix family side by side,
# sectors outermost, every column rescaled to max |entry| 1
function stack_suffixes(fam::WordFamily, Ms::Vector, halflogp::Vector{Float64})
    M = reduce(catdomain, Ms)
    s = _safe_scales(vec(maximum(abs, dense_block(M); dims = 1)))   # largest |entry| of every column
    M = M * DiagonalTensorMap(1 ./ s, domain(M)[1])
    return WordFamily(M, repeat(fam.logs, length(Ms)) .+ log.(s), reduce(vcat, [fam.halflogp .+ h for h in halflogp]))
end

# All one-site extensions (prefix, p) of the prefixes on site i, sectors outermost: rows of C G_i[p], stacked
extend_prefix_family(fam::WordFamily, Gi::Vector, halflogp::Vector{Float64}) = stack_prefixes(fam, [fam.M * g for g in Gi], halflogp)

# All one-site extensions (p, suffix) of the suffixes on site i, sectors outermost: columns of G_i[p] R, side by side
extend_suffix_family(fam::WordFamily, Gi::Vector, halflogp::Vector{Float64}) = stack_suffixes(fam, [g * fam.M for g in Gi], halflogp)

boundary_family(ev::PartitionEvaluator, ::Symbol) = empty_family(ev.S)
extend_prefix(ev::PartitionEvaluator, fam::WordFamily, i::Int) = extend_prefix_family(fam, ev.G[i], ev.h[i])
extend_suffix(ev::PartitionEvaluator, fam::WordFamily, i::Int) = extend_suffix_family(fam, ev.G[i], ev.h[i])

# The empty word on the left (ℂ^1 ← V_1) and right (V_{L+1} ← ℂ^1) boundary; both bonds are one-dimensional
boundary_family(ev::DirectEvaluator, side::Symbol) = WordFamily(side === :left ?
        ones(ComplexF64, trivial_space(ev.S, 1) ← left_space(ev.source, 1)) :
        ones(ComplexF64, right_space(ev.source, length(ev)) ← trivial_space(ev.S, 1)), [0.0], [0.0])

# Extensions by every label p of site i: the environments grown by the four layers of sector p (sectors in parallel)
extend_prefix(ev::DirectEvaluator, fam::WordFamily, i::Int) =
    stack_prefixes(fam, sector_map(p -> prefix_sector(ev.source, i, p, fam.M), 1:num_labels(ev, i)), zeros(num_labels(ev, i)))
extend_suffix(ev::DirectEvaluator, fam::WordFamily, i::Int) =
    stack_suffixes(fam, sector_map(p -> suffix_sector(ev.source, i, p, fam.M), 1:num_labels(ev, i)), zeros(num_labels(ev, i)))

# Keep the words idx of a prefix (rows) or suffix (columns) family
select_prefixes(fam::WordFamily, idx) = WordFamily(select_rows(idx, family_size(fam), spacetype(fam.M)) * fam.M, fam.logs[idx], fam.halflogp[idx])
select_suffixes(fam::WordFamily, idx) = WordFamily(fam.M * select_rows(idx, family_size(fam), spacetype(fam.M))', fam.logs[idx], fam.halflogp[idx])

# Phase diagnostics of all queried partition entries
mutable struct CrossDiagnostics
    examined::Int           # number of queried entries
    max_phase::Float64      # maximal |arg Z(w)|
    negative_real::Int      # entries with Re Z(w) < 0
    large_phase::Int        # entries with |arg Z(w)| > π/2
end
CrossDiagnostics() = CrossDiagnostics(0, 0.0, 0, 0)

# Magnitude policy for a block of queried (scaled) partition values: record the phases, fail on zero or nonfinite
# values and return log|Z| = offsets + log|overlap|
function magnitude_logs(overlap::AbstractMatrix, offsets::AbstractMatrix, diag::CrossDiagnostics)
    phase = angle.(overlap)
    diag.examined += length(overlap)
    diag.max_phase = max(diag.max_phase, maximum(abs, phase))
    diag.negative_real += count(<(0), real.(overlap))
    diag.large_phase += count(>(π/2), abs.(phase))
    all(isfinite, overlap) && all(isfinite, offsets) && !any(iszero, overlap) || throw(DomainError(overlap, "zero or nonfinite partition query"))
    return offsets .+ log.(abs.(overlap))
end

# log|Z(w)| for every pair (prefix a, suffix b), w = C[a] ⊕ R[b], from one matrix product.
# The prior √P(w) is removed once per label through halflogp (zero for the direct evaluator)
function log_abs_partition(ev::Union{PartitionEvaluator, DirectEvaluator}, C::WordFamily, R::WordFamily, diag::CrossDiagnostics)
    overlap = Matrix(dense_block(C.M * R.M))
    offsets = ev.λ .+ (C.logs .- C.halflogp) .+ transpose(R.logs .- R.halflogp)
    return magnitude_logs(overlap, offsets, diag)
end

#==========================================================================================
 Step 2: pivot selection
==========================================================================================#

# Select up to width rows of the target exp(logs) by a column-pivoted QR of its transpose (greedy volume maximization;
# MatrixAlgebraKit has no pivoted QR, so LinearAlgebra is used on the small target matrix)
function pivot_rows(logs::AbstractMatrix, width::Int)
    target = exp.(logs .- maximum(logs))
    all(isfinite, target) && !any(iszero, target) || throw(DomainError(logs, "pivot target exceeds exponential range"))
    pivots = qr(transpose(target), ColumnNorm()).p
    return pivots[1:min(width, length(pivots))]
end

#==========================================================================================
 Step 3: the nested cross
==========================================================================================#

# Soft cap of a target t = power·log|Z| at the bound b = |power| cap: b tanh(t / b), smooth and odd, so the filter follows
# |Z|^power where |log Z| ≪ cap and saturates beyond (collapsed, negligible-prior words no longer drive the fit)
soft_cap(t, bound) = bound * tanh(t / bound)

# Nested QR-pivoted cross of the targets power·log|Z(w)| (soft capped at |log Z| ~ cap, nothing: no cap), with Z queried
# through the evaluator ev.
# left[i+1] holds the prefixes on sites 1..i, right[i+1] the suffixes on sites i+1..L. Every family is built by
# extending its neighbour, so the families are nested. Returns the cut blocks H[i][a, b] = power·log|Z(left_i[a] ⊕ right_i[b])|
# for i = 1..L-1, the site blocks K[i][p][a, c] = power·log|Z(left_{i-1}[a] ⊕ p ⊕ right_i[c])| for i = 1..L, the phase
# diagnostics and the space type of the filter
function collect_nested_cross(ev::CrossEvaluator; width::Int = 32, cycles::Int = 2, power::Real = -0.5, cap = nothing,
                              rng::AbstractRNG = Random.default_rng(), to::TimerOutput = TimerOutput())
    L = length(ev)
    diag = CrossDiagnostics()
    isnothing(cap) || cap > 0 || throw(ArgumentError("cap should be positive"))
    raw_targets(C, R) = power .* log_abs_partition(ev, C, R, diag)
    targets(C, R) = isnothing(cap) ? raw_targets(C, R) : soft_cap.(raw_targets(C, R), abs(power) * cap)

    # Random initial suffixes, from right to left
    left = Vector{Any}(undef, L)
    right = Vector{Any}(undef, L+1)
    left[1], right[L+1] = boundary_family(ev, :left), boundary_family(ev, :right)
    @timeit to "initial_suffixes" for i in L-1:-1:1
        candidates = extend_suffix(ev, right[i+2], i+1)
        n = family_size(candidates)
        right[i+1] = select_suffixes(candidates, randperm(rng, n)[1:min(width, n)])
    end

    for _ in 1:cycles
        # Prefix sweep against the current suffixes
        @timeit to "prefix_sweep" for i in 1:L-1
            candidates = extend_prefix(ev, left[i], i)
            left[i+1] = select_prefixes(candidates, pivot_rows(targets(candidates, right[i+1]), width))
        end
        # Suffix sweep against the new prefixes
        @timeit to "suffix_sweep" for i in L-1:-1:1
            candidates = extend_suffix(ev, right[i+2], i+1)
            right[i+1] = select_suffixes(candidates, pivot_rows(transpose(targets(left[i+1], candidates)), width))
        end
    end

    @timeit to "cut_blocks" H = [targets(left[i+1], right[i+1]) for i in 1:L-1]
    @timeit to "site_blocks" K = map(1:L) do i
        n = family_size(left[i])
        logs = targets(extend_prefix(ev, left[i], i), right[i+1])
        [logs[(p-1)*n .+ (1:n), :] for p in 1:num_labels(ev, i)]
    end
    return H, K, diag, filter_spacetype(ev)
end

collect_nested_cross(Z::ScalarPartition; kwargs...) = collect_nested_cross(PartitionEvaluator(Z); kwargs...)

#==========================================================================================
 Step 4: reconstruction of the filter cores (CUR)
==========================================================================================#

# Filter f ≈ K₁ H₁⁺ K₂ ⋯ H_{L-1}⁺ K_L from the cross blocks. All blocks are exponentiated with one common shift σ,
# which is restored in log_scale. Each cut block is truncated to the smallest rank whose relative discarded tail is at
# most tail_tol (capped by max_rank and the numerical support s > 1e-12 s₁); discarded singular values are never
# inverted. Returns the filter, its ranks and whether every cut met the tail tolerance
function reconstruct_filter(H::Vector{<:AbstractMatrix}, K::Vector{<:Vector{<:AbstractMatrix}}; max_rank::Int = 32,
                            tail_tol::Real = 1e-8, S::Type{<:ElementarySpace} = ComplexSpace, to::TimerOutput = TimerOutput())
    L = length(K)
    σ = maximum(maximum(maximum, Ki) for Ki in K)
    (L > 1) && (σ = max(σ, maximum(maximum, H)))
    function shifted(b)
        v = exp.(b .- σ)
        all(isfinite, v) && !any(iszero, v) || throw(DomainError(b, "cross targets exceed exponential range"))
        return trivial_tensor(v, S, (size(b, 1),), (size(b, 2),))
    end

    trunc = truncrank(max_rank) & truncerror(; rtol = tail_tol) & trunctol(; rtol = 1e-12, p = Inf)
    @timeit to "svd_cuts" cuts = map(H) do b
        Hb = shifted(b)
        U, Σ, Vh, ϵ = robust_svd_trunc(Hb; trunc = trunc)
        (left = inv(Σ) * U', right = Vh', met = ϵ <= tail_tol * LinearAlgebra.norm(Hb))   # H⁺ = Vh' Σ⁻¹ U'
    end

    # F_i[p] = S_{i-1}⁻¹ U_{i-1}' K̃_i[p] V_i
    @timeit to "cores" opp = map(1:L) do i
        map(K[i]) do k
            core = shifted(k)
            (i > 1) && (core = cuts[i-1].left * core)
            (i < L) && (core = core * cuts[i].right)
            isfinite(LinearAlgebra.norm(core)) || throw(DomainError(core, "filter core exceeds floating point range"))
            complex(core)
        end
    end
    ranks = [bond_dim(domain(c.right)) for c in cuts]
    return FiniteDisorderFilter(opp, σ), ranks, all(c.met for c in cuts)
end

#==========================================================================================
 Step 5: entry points
==========================================================================================#

# Filter f(w) ≈ |Z(w)|^power (power = -½: the normalization filter; cap: soft cap, see soft_cap) from the cross of an
# evaluator. Returns the filter
# and a NamedTuple with its bond dimensions, whether every cut met tail_tol and the phase diagnostics of the cross
function normalization_filter(ev::CrossEvaluator; width::Int = 32, cycles::Int = 2, max_rank::Int = 32, tail_tol::Real = 1e-8,
                              power::Real = -0.5, cap = nothing, rng::AbstractRNG = Random.default_rng(), to::TimerOutput = TimerOutput())
    @timeit to "collect_nested_cross" H, K, diag, S = collect_nested_cross(ev; width = width, cycles = cycles, power = power, cap = cap,
                                                                           rng = rng, to = to)
    @timeit to "reconstruct_filter" F, ranks, met = reconstruct_filter(H, K; max_rank = max_rank, tail_tol = tail_tol, S = S, to = to)
    return F, (filter_ranks = ranks, filter_met = met, cross = diag)
end

# Filter from a compressed partition function
normalization_filter(Z::ScalarPartition; kwargs...) = normalization_filter(PartitionEvaluator(Z); kwargs...)

# Normalization filter of the evolved state Us ψ (or of ψ itself). normalization selects how Z(w) is queried:
#   :direct     exactly per word, from the layers ψ, Us, Ūs, ψ̄ (DirectEvaluator), the default
#   :partition  compress first: SRC of √P Z with rank cap max_rank and relative tolerance partition_rtol, then the
#               cross of the compressed partition
# partition_ranks is empty and partition_met true for :direct
function normalization_filter(ψ::FiniteDisorderMPS, Us::Union{Nothing, FiniteDisorderMPO} = nothing; normalization::Symbol = :direct,
                              max_rank::Int = 32, partition_rtol::Real = 1e-10, rank_threshold::Real = 1e-13, width::Int = 32,
                              cycles::Int = 2, tail_tol::Real = 1e-8, power::Real = -0.5, rng::AbstractRNG = Random.default_rng(),
                              to::TimerOutput = TimerOutput())
    if normalization === :direct
        any(p -> any(<=(0), p), ψ.ps) && throw(ArgumentError("the normalization filter requires strictly positive disorder probabilities"))
        ev = isnothing(Us) ? DirectEvaluator(ψ) : DirectEvaluator(ψ, Us)
        F, finfo = normalization_filter(ev; width = width, cycles = cycles, max_rank = max_rank, tail_tol = tail_tol, power = power,
                                        rng = rng, to = to)
        return F, (finfo..., partition_ranks = Int[], partition_met = true)
    elseif normalization === :partition
        @timeit to "src_partition" Z, zinfo = isnothing(Us) ?
            src_partition(ψ; max_rank = max_rank, rtol = partition_rtol, rank_threshold = rank_threshold, rng = rng, to = to) :
            src_partition(ψ, Us; max_rank = max_rank, rtol = partition_rtol, rank_threshold = rank_threshold, rng = rng, to = to)
        F, finfo = normalization_filter(Z; width = width, cycles = cycles, max_rank = max_rank, tail_tol = tail_tol, power = power,
                                        rng = rng, to = to)
        return F, (finfo..., partition_ranks = bond_dimensions(Z), partition_met = zinfo.target_met)
    end
    throw(ArgumentError("normalization should be :direct or :partition, got $(normalization)"))
end
