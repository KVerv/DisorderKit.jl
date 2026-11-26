# Successive randomized compression (SRC) of the implicit products √P(w) Z(w) of W ψ and f ⊙ (W ψ), without forming them,
# and of the scalar functions of the implicit ITE: the energy √P(w) ⟨ψ_w|H_w|ψ_w⟩ and Hadamard products of scalar trains.
# The step numbers refer to the SRC chapter of docs/FiniteNormalizedITE (Steps 0-7 and the section on the first cut i = L).
#
# Design: the SRC algorithm (Steps 1-7) is written as if the input were an explicit MPS with site tensors
#   M_i : V_i ← X_i ⊗ R_i
# and only touches site i of the source P through the two primitives apply_suffix(P, i, S) and
# apply_prefix(P, i, C, Ω) (section "Site tensors"), which act as the explicit M_i would without forming it.
# The composite bonds V_i are kept as multi-leg ProductSpaces: TensorKit's *, ' and qr work on them directly, so
# no fusing isomorphism is needed.
#
# Dimensions (docs, table "Dimensions and symbols"): d spin dimension, q = q_i number of disorder sectors of site i, D_i the bond at cut i
# of the MPS that SRC builds (capped by D_max = max_rank or maxD), n_i = dim X_i the local dimension of the compressed
# tensor (q for the partition, d q for the state), K the number of test vectors (sketch columns), m the number of basis
# vectors, rows = n_i D_i.
#
# Conventions (as in the docs, "Spaces and objects"):
#   V_i = left_space(P, i)        composite left bond of site i (product of the layer bonds)
#   R_i = right_space(P, i)       composite right bond of site i (= V_{i+1})
#   X_i = physical_space(P, i)    physical legs: ℂ^q (partition) or (ℂ^d)' ⊗ ℂ^q (physical, spin s fastest)
#   site tensor  M_i : V_i ← R_i ⊗ X_i
#   suffix       S_i : R_i ← ℂ^{D_i}
#   cut-local    J_i : V_i ← ℂ^{D_i} ⊗ X_i      (J_i = M_i S_i)
#   prefix       C_{i-1} : ℂ^K ← V_i            (one row per Khatri-Rao test vector)
#   sketch       Z : ℂ^{D_i} ⊗ X_i ← ℂ^K        (Z = (C_{i-1} J_i)')
#   basis        Q : ℂ^{D_i} ⊗ X_i ← ℂ^m
#   core         G_i : ℂ^{D_{i-1}} ⊗ X_i' ← ℂ^{D_i}   (MPS tensor: virtual ⊗ physical ← virtual, D_{i-1} = m),
#                X_i' = ℂ^q' ⊗ ℂ^d for the physical source (disorder leg first)
# Layer conventions (MPSKit): A[a s; b], W[h s; t j] (s output, t input), f[x; y].
#
# General sectors: every contraction is planar (@plansor, which is @tensor for bosonic sectors) and legs only move by
# planar transposes (repartition, transpose), never by permute, so the same code runs for anyonic sectors (e.g.
# Fibonacci) as well. The leg orders are chosen for that: in the composite bonds the filter layer (trivial sectors) is
# the lowest layer, x ⊗ a ⊗ h, so the output spin of W leaves the network upwards without crossing a layer, and in J_i
# the bond ℂ^{D_i} comes before X_i, so Q' : ℂ^m ← ℂ^{D_i} ⊗ X_i is a planar transpose of the MPS core.
#
# Note: DisorderKit defines its own `norm`, so this file always writes LinearAlgebra.norm.

#==========================================================================================
 Step 0: the sources (implicit products) and the scales
==========================================================================================#

# √P(w) Z(w) of W A from the four layers A, W, W̄, Ā; physical index the sector u (n_i = q).
# A[i][u], W[i][u]: layers of site i in sector u; g[i][u] = √p_u of sector u on site i
struct PartitionSource
    A::Vector{<:Vector{<:AbstractMPSTensor}}
    W::Vector{<:Vector{<:AbstractMPOTensor}}
    g::Vector{Vector{Float64}}
end

# Σ_w √P(w) |w⟩ ⊗ f(w) W_w|A_w⟩ from the three layers A, W, f; physical index (s, u), s fastest (n_i = d q)
struct PhysicalSource
    A::Vector{<:Vector{<:AbstractMPSTensor}}
    W::Vector{<:Vector{<:AbstractMPOTensor}}
    f::Vector{<:Vector{<:AbstractBondTensor}}
    g::Vector{Vector{Float64}}
end

# √P(w) ⟨ψ_w|H_w|ψ_w⟩ from the three layers A, H, Ā (H an MPO, e.g. the shifted Hamiltonian H₁ of the implicit ITE);
# physical index the sector u (n_i = q)
struct EnergySource
    A::Vector{<:Vector{<:AbstractMPSTensor}}
    H::Vector{<:Vector{<:AbstractMPOTensor}}
    g::Vector{Vector{Float64}}
end

# Hadamard product g(w) a(w) b(w) of two scalar tensor trains given by their sector matrices a[i][u], b[i][u]
# (ℂ^{D_{i-1}} ← ℂ^{D_i}, trivial sectors); physical index the sector u (n_i = q).
# E.g. a = √P R (an energy SRC) and b = Z⁻¹ (an inverse-norm filter), g = 1
struct PairSource
    a::Vector{<:Vector{<:AbstractBondTensor}}
    b::Vector{<:Vector{<:AbstractBondTensor}}
    g::Vector{Vector{Float64}}
end

# Sources with a scalar output (physical index the sector u only), compressed partition-style
const ScalarSource = Union{PartitionSource, EnergySource, PairSource}
const Source = Union{ScalarSource, PhysicalSource}

Base.length(P::Source) = length(P.g)

# The layers of site i (sector 1), and the space type and scalar type of the source
site_layers(P::PartitionSource, i::Int) = (P.A[i][1], P.W[i][1])
site_layers(P::PhysicalSource, i::Int) = (P.A[i][1], P.W[i][1], P.f[i][1])
site_layers(P::EnergySource, i::Int) = (P.A[i][1], P.H[i][1])
site_layers(P::PairSource, i::Int) = (P.a[i][1], P.b[i][1])
source_spacetype(P::Source) = spacetype(first(site_layers(P, 1)))
site_scalartype(P::Source, i::Int) = promote_type(map(scalartype, site_layers(P, i))...)

# Composite left bond V_i of site i: a ⊗ h ⊗ h' ⊗ a' (partition), x ⊗ a ⊗ h (physical, filter layer lowest)
left_space(P::PartitionSource, i::Int) = space(P.A[i][1], 1) ⊗ space(P.W[i][1], 1) ⊗ space(P.W[i][1], 1)' ⊗ space(P.A[i][1], 1)'
left_space(P::PhysicalSource, i::Int) = space(P.f[i][1], 1) ⊗ space(P.A[i][1], 1) ⊗ space(P.W[i][1], 1)
left_space(P::EnergySource, i::Int) = space(P.A[i][1], 1) ⊗ space(P.H[i][1], 1) ⊗ space(P.A[i][1], 1)'
left_space(P::PairSource, i::Int) = space(P.a[i][1], 1) ⊗ space(P.b[i][1], 1)

# Composite right bond R_i of site i (= V_{i+1}); built from the domains so that R_L (one-dimensional) works too
right_space(P::PartitionSource, i::Int) = domain(P.A[i][1])[1] ⊗ domain(P.W[i][1])[2] ⊗ domain(P.W[i][1])[2]' ⊗ domain(P.A[i][1])[1]'
right_space(P::PhysicalSource, i::Int) = domain(P.f[i][1])[1] ⊗ domain(P.A[i][1])[1] ⊗ domain(P.W[i][1])[2]
right_space(P::EnergySource, i::Int) = domain(P.A[i][1])[1] ⊗ domain(P.H[i][1])[2] ⊗ domain(P.A[i][1])[1]'
right_space(P::PairSource, i::Int) = domain(P.a[i][1])[1] ⊗ domain(P.b[i][1])[1]

# Physical legs X_i of site i: ℂ^q (scalar sources) or (ℂ^d)' ⊗ ℂ^q (physical)
physical_space(P::ScalarSource, i::Int) = ProductSpace(trivial_space(source_spacetype(P), length(P.g[i])))
physical_space(P::PhysicalSource, i::Int) = space(P.W[i][1], 2)' ⊗ trivial_space(source_spacetype(P), length(P.g[i]))

# Dimension n_i of the physical legs X_i
physical_dim(P::Source, i::Int) = bond_dim(physical_space(P, i))

# Divide every site of a layer by its largest entry (over all sectors).
# Returns (scaled layers, Σ log(max entry)); the scale is put back in the entry points (Step 7)
function rescale_layers(layers::Vector{<:Vector{<:AbstractTensorMap}})
    log_scale = 0.0
    scaled = similar(layers)
    for (i, X) in enumerate(layers)                             # X[u]: layer of site i in sector u
        m = maximum(T -> LinearAlgebra.norm(T, Inf), X)          # largest |entry| over all sectors of site i
        all(T -> all(((_, b),) -> all(isfinite, b), blocks(T)), X) || throw(DomainError(m, "nonfinite layer at site $i"))
        if m > 0
            X = X ./ m
            log_scale += log(m)
        end
        scaled[i] = X
    end
    return scaled, log_scale
end

# Identity MPO layers W[1 s; t 1] = δ_st for every site and sector, for the partition of an unevolved ψ
function identity_layers(ψ::FiniteDisorderMPS)
    return map(1:length(ψ)) do i
        s = space(ψ[i, 1], 2)                                    # physical space of site i
        W = MPSKit.add_util_leg(id(ComplexF64, s))               # W[1 s; t 1]: 1 ⊗ s ← s ⊗ 1
        fill(W, length(ψ.ps[i]))
    end
end

#==========================================================================================
 Site tensors: the interface between the SRC algorithm and the source
==========================================================================================#

# Intermediates of the site contractions are freed right away instead of being left to the GC
const site_allocator = TensorKit.TensorOperations.ManualAllocator()

# Dense array of a tensor between trivially graded spaces, as a view on its data: codomain legs first, every leg
# fastest-first as in convert(Array, t)
dense_view(t::AbstractTensorMap, dims...) = reshape(block(t, Trivial()), dims...)

# Step 1 primitive: J = M_i S, i.e. J[v; r x] = Σ_w M_i[v; w x] S[w; r].  S: R_i ← ℂ^{D_i}, J: V_i ← ℂ^{D_i} ⊗ X_i.
# Partition: Σ_u e_u ⊗ g_u (A_u W_u W̄_u Ā_u S), e_u the sector-u basis covector on X_i.
# Contract S with the four layers of sector u (bond legs unfused), weight g_u, write it into physical index u of J.
# Only the trivial block of J is nonzero (ℂ^{D_i} and ℂ^q carry no charge, the network is invariant), for every sector type.
# The same for every scalar source, through its suffix_sector (weighted) and prefix_sector (unweighted)
function apply_suffix(P::ScalarSource, i::Int, S::AbstractTensorMap)
    q = length(P.g[i])
    T = promote_type(scalartype(S), site_scalartype(P, i))
    J = zeros(T, left_space(P, i) ← domain(S) ⊗ physical_space(P, i))            # every sector u is written below
    Jb = dense_block(J)                                                           # trivial sector: everything for ℂ
    Jd = reshape(Jb, size(Jb, 1), :, q)                                           # J[v, r, u]
    Xs = sector_map(u -> suffix_sector(P, i, u, S), eachindex(P.g[i]))   # the sectors in parallel (several Julia threads)
    for (u, X) in enumerate(Xs)
        Jd[:, :, u] .= dense_block(X)
    end
    return J
end

# Suffix S: R_i ← ℂ^D contracted with the four layers of sector u of site i, weighted by g_u: V_i ← ℂ^D.
# Explicit order, 5-25% faster than opt=true at D_i = 4..16
function suffix_sector(P::PartitionSource, i::Int, u::Int, S::AbstractTensorMap)
    A, W, g = P.A[i][u], P.W[i][u], P.g[i][u]
    @plansor allocator=site_allocator X[-1 -2 -3 -4; -5] := g * ((((S[1 3 5 7; -5] * A[-1 2; 1]) * W[-2 4; 2 3]) * conj(W[-3 4; 6 5])) * conj(A[-4 6; 7]))
end

# Prefix C: ℂ^K ← V_i contracted with the four layers of sector u of site i (unweighted): ℂ^K ← R_i
function prefix_sector(P::PartitionSource, i::Int, u::Int, C::AbstractTensorMap)
    A, W = P.A[i][u], P.W[i][u]
    @plansor opt=true allocator=site_allocator X[-1; -2 -3 -4 -5] := C[-1; 1 3 5 7] * A[1 2; -2] * W[3 4; 2 -3] * conj(W[5 4; 6 -4]) * conj(A[7 6; -5])
end

# Energy source: S: R_i ← ℂ^D contracted with A_u, H_u, Ā_u of site i, weighted by g_u: V_i ← ℂ^D
function suffix_sector(P::EnergySource, i::Int, u::Int, S::AbstractTensorMap)
    A, H, g = P.A[i][u], P.H[i][u], P.g[i][u]
    @plansor allocator=site_allocator X[-1 -2 -3; -4] := g * (((S[1 3 5; -4] * A[-1 2; 1]) * H[-2 4; 2 3]) * conj(A[-3 4; 5]))
end

function prefix_sector(P::EnergySource, i::Int, u::Int, C::AbstractTensorMap)
    A, H = P.A[i][u], P.H[i][u]
    @plansor allocator=site_allocator X[-1; -2 -3 -4] := ((C[-1; 1 3 5] * A[1 2; -2]) * H[3 4; 2 -3]) * conj(A[5 4; -4])
end

# Pair source: one sector matrix on each bond leg
function suffix_sector(P::PairSource, i::Int, u::Int, S::AbstractTensorMap)
    a, b, g = P.a[i][u], P.b[i][u], P.g[i][u]
    @plansor X[-1 -2; -3] := g * a[-1; 1] * (b[-2; 2] * S[1 2; -3])
end

function prefix_sector(P::PairSource, i::Int, u::Int, C::AbstractTensorMap)
    a, b = P.a[i][u], P.b[i][u]
    @plansor X[-1; -2 -3] := (C[-1; 1 2] * a[1; -2]) * b[2; -3]
end

# Physical source: per sector u contract S with A_u, W_u, f_u, keep the spin leg s open,
# weight g_u, write it into physical index (s, u) of J
function apply_suffix(P::PhysicalSource, i::Int, S::AbstractTensorMap)
    is_graded(P) && return apply_suffix_graded(P, i, S)
    q = length(P.g[i])
    d = dim(space(P.W[i][1], 2))
    T = promote_type(scalartype(S), scalartype(P.A[i][1]), scalartype(P.W[i][1]), scalartype(P.f[i][1]))
    J = TensorMap{T}(undef, left_space(P, i) ← domain(S) ⊗ physical_space(P, i))   # V_i ← ℂ^{D_i} ⊗ (ℂ^d)' ⊗ ℂ^q
    Jd = dense_view(J, dim(codomain(J)), dim(domain(S)), d, q)                    # J[v, r, s, u]
    Xs = sector_map(u -> suffix_layers(P, i, u, P.g[i][u], S), eachindex(P.g[i]))
    for (u, X) in enumerate(Xs)
        Jd[:, :, :, u] .= dense_view(X, dim(codomain(J)), dim(domain(S)), d)
    end
    return J
end

# X[x a h; r s] = g S[y b j; r] f[x; y] A[a t; b] W[h s; t j]: the suffix contracted with the layers of sector u of site i,
# the output spin s of W open: V_i ← ℂ^{D_i} ⊗ (ℂ^d)'
suffix_layers(P::PhysicalSource, i::Int, u::Int, g::Real, S::AbstractTensorMap) =
    @plansor opt=true allocator=site_allocator X[-1 -2 -3; -4 -5] := g * S[1 2 4; -4] * P.f[i][u][-1; 1] * P.A[i][u][-2 3; 2] * P.W[i][u][-3 -5; 3 4]

# Prefix C: ℂ^K ← V_i contracted with the layers of sector u of site i, the output spin s of W open:
# X[k; y b j s] = C[k; x a h] f[x; y] A[a t; b] W[h s; t j], ℂ^K ← R_i ⊗ (ℂ^d)'
prefix_layers(P::PhysicalSource, i::Int, u::Int, C::AbstractTensorMap) =
    @plansor opt=true allocator=site_allocator X[-1; -2 -3 -4 -5] := C[-1; 1 2 3] * P.f[i][u][1; -2] * P.A[i][u][2 4; -3] * P.W[i][u][3 -5; 4 -4]

# Step 3 primitive (Khatri-Rao): C′[k; w] = Σ_{v,x} C[k; v] M_i[v; x w] Ω[x, k]; row k uses column k of Ω.
# C: ℂ^K ← V_i, Ω: n_i × K (x linear, s fastest), C′: ℂ^K ← R_i.
# Partition: Σ_u (Diag(g_u Ω[u, :]) C) contracted with the four layers of u; the row weights commute with the
# contraction, so they are applied to C (K × dim V_i) instead of the result.
# The sector δ of M_i becomes the loop over u; no copy tensor needed
function apply_prefix(P::ScalarSource, i::Int, C::AbstractTensorMap, Ω::AbstractMatrix)
    K = codomain(C)[1]
    T = promote_type(scalartype(C), eltype(Ω), site_scalartype(P, i))
    out = zeros(T, K ← right_space(P, i))
    Xs = sector_map(eachindex(P.g[i])) do u           # the sectors in parallel, summed in order below
        Cw = DiagonalTensorMap(P.g[i][u] .* Ω[u, :], K) * C   # row k of C scaled by g_u Ω[u, k]
        prefix_sector(P, i, u, Cw)
    end
    for X in Xs
        LinearAlgebra.axpy!(true, X, out)
    end
    return out
end

# Physical source: per u contract C with A_u, W_u with s open, then f_u, then
# out[k; ⋯] += Σ_s g_u Ω[(u-1) d + s, k] X[k; ⋯ s] in place on the dense arrays
function apply_prefix(P::PhysicalSource, i::Int, C::AbstractTensorMap, Ω::AbstractMatrix)
    K = codomain(C)[1]
    d = dim(space(P.W[i][1], 2))
    T = promote_type(scalartype(C), eltype(Ω), scalartype(P.A[i][1]), scalartype(P.W[i][1]), scalartype(P.f[i][1]))
    out = zeros(T, K ← right_space(P, i))
    outd = block(out, Trivial())                      # out[k, w]
    Xs = sector_map(u -> prefix_layers(P, i, u, C), eachindex(P.g[i]))   # X[k; y b j s], the sectors in parallel
    for (u, (g, X)) in enumerate(zip(P.g[i], Xs))
        Xd = dense_view(X, dim(K), size(outd, 2), d)  # X[k, w, s]
        for s in 1:d
            weights = g .* view(Ω, (u - 1) * d + s, :)   # weight of row k: g_u Ω[(s, u), k], s fastest
            outd .+= weights .* view(Xd, :, :, s)
        end
    end
    return out
end

# The explicit site tensor M_i : V_i ← R_i ⊗ X_i, for tests on small systems only
function dense(P::Source, i::Int)
    R, X = right_space(P, i), physical_space(P, i)
    iso = isomorphism(fuse(R), R)                      # apply_suffix takes S with a single domain leg
    return apply_suffix(P, i, iso') * (iso ⊗ id(X))
end

#==========================================================================================
 Step 3: Khatri-Rao prefix sketches
==========================================================================================#

# Prefix sketches shared by all cuts: C[j] holds C_{j-1}: ℂ^width ← V_j (C_0 = 1), logs[j] the log scale of every row.
# The prefixes are built with apply_prefix only.
# storage = :dense keeps C[j] for every site. storage = :sparse keeps only the checkpoints j = 1, 1 + interval, … and the
# tape of Gaussian test vectors (tape[j]: the Ω that maps C_{j-1} to C_j, n_j × width); any other prefix is replayed
# exactly from the checkpoint below it (prefix), and the replayed segment is cached, since the cuts run right to left
# through it. The random numbers are drawn exactly as for :dense, so both give the same rows (up to rounding)
mutable struct PrefixStore{TP<:Source, R<:AbstractRNG}
    P::TP
    rng::R
    C::Vector{Any}
    logs::Vector{Vector{Float64}}
    width::Int
    storage::Symbol
    interval::Int
    tape::Vector{Matrix{ComplexF64}}
    cache::Dict{Int, Any}
end

function PrefixStore(P::Source, rng::AbstractRNG; storage::Symbol = :dense, interval::Int = 16)
    storage in (:dense, :sparse) || throw(ArgumentError("prefix storage should be :dense or :sparse"))
    interval >= 1 || throw(ArgumentError("checkpoint interval should be positive"))
    L = length(P)
    return PrefixStore(P, rng, Any[nothing for _ in 1:L], [Float64[] for _ in 1:L], 0, storage, interval,
                       [zeros(ComplexF64, physical_dim(P, j), 0) for j in 1:L], Dict{Int, Any}())
end

# Whether the prefix of site i is kept permanently
is_checkpoint(store::PrefixStore, i::Int) = store.storage === :dense || (i - 1) % store.interval == 0

# One prefix step C_{i-1} → C_i: apply_prefix with the test vectors Ω of site i-1, every row rescaled to max |entry| 1.
# Returns (C_i, log scales of its rows)
function prefix_step(P::Source, i::Int, C::AbstractTensorMap, Ω::AbstractMatrix)
    C = apply_prefix(P, i - 1, C, Ω)
    s = row_scales(C)
    all(isfinite, s) || throw(DomainError(s, "nonfinite prefix sketch at site $i"))
    s[s .== 0] .= 1.0
    return DiagonalTensorMap(1 ./ s, codomain(C)[1]) * C, log.(s)
end

# Append ncols fresh Gaussian rows to the prefixes of the sites 1..top (the first call builds all sites 1..L):
# C_i = apply_prefix(P, i, C_{i-1}, randn(physical_dim(P, i), ncols)), rescaled per row
function extend_prefixes!(store::PrefixStore, ncols::Int, top::Int)
    P, rng = store.P, store.rng
    C = ones(ComplexF64, trivial_space(source_spacetype(P), ncols) ← left_space(P, 1))   # C_0 = 1 for every new row (V_1 is one-dimensional)
    logs = zeros(ncols)                                           # log scale of every new row
    for i in 1:top
        if i > 1
            n = physical_dim(P, i - 1)                            # n_{i-1}
            Ω = (randn(rng, n, ncols) + im * randn(rng, n, ncols)) / sqrt(2)   # complex Gaussian test vectors
            store.storage === :sparse && (store.tape[i-1] = hcat(store.tape[i-1], Ω))
            C, ls = prefix_step(P, i, C, Ω)                       # C_{i-1} from C_{i-2}
            logs = logs .+ ls
        end
        if is_checkpoint(store, i)
            store.C[i] = store.width == 0 ? C : catcodomain(store.C[i], C)   # new rows below the old ones
        elseif haskey(store.cache, i)
            store.cache[i] = catcodomain(store.cache[i], C)
        end
        append!(store.logs[i], logs)
    end
    store.width += ncols
    return store
end

# Prefix of site i (all width rows): stored, cached, or replayed from the checkpoint below i (which then replaces the cache)
function prefix(store::PrefixStore, i::Int)
    is_checkpoint(store, i) && return store.C[i]
    haskey(store.cache, i) && return store.cache[i]
    c = i - (i - 1) % store.interval                              # checkpoint below i
    empty!(store.cache)
    C = store.C[c]
    for j in c+1:i
        C, _ = prefix_step(store.P, j, C, store.tape[j-1])
        store.cache[j] = C
    end
    return C
end

# The prefixes of site i are no longer needed (the cuts run right to left)
function release_prefix!(store::PrefixStore, i::Int)
    store.C[i] = nothing
    delete!(store.cache, i)
    return store
end

# Largest |entry| of every row of C: K ← V with K in the trivial sector (only the trivial block of C is nonzero)
function row_scales(C::AbstractTensorMap)
    b = dense_block(C)
    return size(b, 2) == 0 ? zeros(size(b, 1)) : vec(maximum(abs, b; dims = 2))
end

# Row selection Π: ℂ^|rows| ← ℂ^w that picks the rows `rows` out of w (trivial sector spaces of the space type S)
function select_rows(rows, w::Int, S::Type{<:ElementarySpace} = ComplexSpace)
    Π = zeros(ComplexF64, length(rows), w)
    for (k, r) in enumerate(rows)
        Π[k, r] = 1
    end
    return trivial_tensor(Π, S, (length(rows),), (w,))
end

# Sketch columns of cut i for the prefix rows cols: Z = (C_{i-1}[cols, :] J)': ℂ^{D_i} ⊗ X_i ← ℂ^|cols|
function sketch_columns(store::PrefixStore, J::AbstractTensorMap, i::Int, cols)
    Cp = prefix(store, i)
    Ci = select_rows(cols, store.width, spacetype(Cp)) * Cp   # C_{i-1}[cols, :]: ℂ^|cols| ← V_i
    return copy((Ci * J)')
end

#==========================================================================================
 Step 4: orthonormal basis of the sketch
==========================================================================================#

# State of one cut (sketch_strategy = :recompute; IncrementalSketchBasis below is the :incremental default): all sketch
# columns Z: ℂ^{D_i} ⊗ X_i ← ℂ^K, stored relative to the common log scale `shift`
# (true column j = exp(shift) Z[:, j]), and their QR factorization Z = Q R, recomputed after every block of columns.
#   rows       dim(ℂ^{D_i} ⊗ X_i), the maximal number of basis vectors
#   threshold  relative singular value cutoff for the numerical rank of R
#   Q          orthonormal ℂ^{D_i} ⊗ X_i ← ℂ^m, m = min(rows, K)
#   R          upper triangular ℂ^m ← ℂ^K
#   rank       numerical rank of R
# m can exceed the rank: for a deficient sketch the Householder QR still returns m orthonormal columns
mutable struct SketchBasis{TZ<:AbstractTensorMap, TQ<:AbstractTensorMap, TR<:AbstractTensorMap}
    rows::Int
    threshold::Float64
    loo_strategy::Symbol
    Z::TZ
    Q::TQ
    R::TR
    shift::Float64
    rank::Int
end

# Empty basis on the space V = ℂ^{D_i} ⊗ X_i
function SketchBasis(V; threshold::Real = 1e-13, loo_strategy::Symbol = :prefix)
    E = trivial_space(spacetype(V), 0)
    return SketchBasis(bond_dim(V), Float64(threshold), loo_strategy, zeros(ComplexF64, V ← E), zeros(ComplexF64, V ← E),
                       zeros(ComplexF64, E ← E), -Inf, 0)
end

sketch_width(basis::SketchBasis) = bond_dim(domain(basis.R))       # K, number of stored sketch columns
basis_size(basis::SketchBasis) = bond_dim(codomain(basis.R))       # m, number of basis vectors

# Singular values of a matrix between trivially graded spaces (trivial symmetry)
matrix_svdvals(t::AbstractTensorMap) = dim(t) == 0 ? Float64[] : svdvals(dense_block(t))

# Append the sketch columns Znew: ℂ^{D_i} ⊗ X_i ← ℂ^nnew with column log scales logs; update Z, Q, R and rank
function append_columns!(basis::SketchBasis, Znew::AbstractTensorMap, logs::AbstractVector{Float64})
    old, nnew = sketch_width(basis), bond_dim(domain(Znew))

    # 1. Common scale: all columns relative to exp(shift), shift the largest log scale so far
    shift = max(basis.shift, maximum(logs))
    scale = old > 0 ? exp(basis.shift - shift) : 1.0           # old columns to the new reference (≤ 1)
    factors = exp.(logs .- shift)                                # new columns relative to the new reference (≤ 1)
    (any(iszero, factors) || scale == 0) && throw(DomainError(shift, "sketch column scale exceeds numerical range"))
    basis.shift = shift
    Zs = Znew * DiagonalTensorMap(factors, domain(Znew)[1])
    basis.Z = catdomain(basis.Z * scale, Zs)

    # 2. Householder QR of all columns: Q orthonormal even for a deficient sketch, m = min(rows, K).
    # Rank and leave-one-out residuals only depend on R'R = Z'Z, so recomputing gives the same results
    basis.Q, basis.R = qr_compact(basis.Z)

    # 3. Numerical rank
    s = matrix_svdvals(basis.R)
    basis.rank = (isempty(s) || s[1] == 0) ? 0 : count(>(basis.threshold * s[1]), s)
    return basis
end

# Incremental Householder QR of a growing matrix Z = [z₁ z₂ …] (rows × K), column by column, in compact WY form
# Q_full = H₁ ⋯ H_m = I - V T V' (LAPACK larfg/larft conventions, H_j = I - τ_j v_j v_j', H_j' x = β e_j). Appending a
# column costs O(rows m) instead of refactorizing all K columns. Q (the first m columns of Q_full) is only formed on
# request; R⁻¹ is updated block by block while R is square and invertible, which gives the leave-one-out residuals of a
# full-rank sketch without an SVD.
#   rows        maximal number of basis vectors (m = min(rows, K))
#   V, T        Householder vectors (rows × m, unit at position j) and the triangular WY factor (m × m)
#   R           m × K, Z = Q R
#   Rinv        K × K, R⁻¹ while invertible
#   Z           rows × K, the columns themselves (for the leave-one-out residuals of a deficient sketch)
mutable struct IncrementalQR
    rows::Int
    Z::Matrix{ComplexF64}
    V::Matrix{ComplexF64}
    T::Matrix{ComplexF64}
    R::Matrix{ComplexF64}
    Rinv::Matrix{ComplexF64}
    invertible::Bool
end

IncrementalQR(rows::Int) = IncrementalQR(rows, zeros(ComplexF64, rows, 0), zeros(ComplexF64, rows, 0), zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 0),
                                         zeros(ComplexF64, 0, 0), true)

qr_width(q::IncrementalQR) = size(q.R, 2)       # K
qr_size(q::IncrementalQR) = size(q.V, 2)        # m

# Y ← Q_full' Y = Y - V T' V' Y
function apply_QH!(q::IncrementalQR, Y::AbstractVecOrMat)
    qr_size(q) > 0 && (Y .-= q.V * (q.T' * (q.V' * Y)))
    return Y
end

# All columns of Z rescaled by the real factor s (a new common column scale): R → s R, R⁻¹ → R⁻¹/s
function rescale!(q::IncrementalQR, s::Real)
    q.Z .*= s
    q.R .*= s
    q.Rinv ./= s
    return q
end

# Append the columns of Z (rows × n), one Householder reflector per column while m < rows
function append_columns!(q::IncrementalQR, Z::AbstractMatrix)
    q.Z = hcat(q.Z, Z)
    for z in eachcol(Z)
        y = apply_QH!(q, Vector{ComplexF64}(z))
        m, K = qr_size(q), qr_width(q)
        if m == q.rows                                           # saturated: no new direction, R gains a column only
            q.R = hcat(q.R, y)
            q.invertible = false
            continue
        end
        # Reflector of x = y[m+1:rows] (zlarfg): H' x = β e₁ with β real
        α = y[m+1]
        xn = LinearAlgebra.norm(view(y, m+2:q.rows))
        v = zeros(ComplexF64, q.rows)
        v[m+1] = 1
        if xn == 0 && imag(α) == 0
            τ, β = zero(ComplexF64), α
        else
            β = -copysign(hypot(abs(α), xn), real(α))
            τ = (β - α) / β
            v[m+2:end] .= view(y, m+2:q.rows) ./ (α - β)
        end
        # WY factor (zlarft, forward columnwise): T ← [T  -τ T V' v; 0  τ]
        t = -τ .* (q.T * (q.V' * v))
        q.T = [q.T t; zeros(ComplexF64, 1, m) τ]
        q.V = hcat(q.V, v)
        # R ← [R  y[1:m]; 0  β], and R⁻¹ ← [R⁻¹  -R⁻¹ y[1:m]/β; 0  1/β] while R is square and β ≠ 0
        r = y[1:m]
        q.R = [q.R r; zeros(ComplexF64, 1, K) β]
        if q.invertible && K == m && β != 0
            q.Rinv = [q.Rinv (-(q.Rinv * r) ./ β); zeros(ComplexF64, 1, K) (1 / β)]
        else
            q.invertible = false
        end
    end
    return q
end

# Explicit Q (rows × m), the first m columns of Q_full
function explicit_Q(q::IncrementalQR)
    m = qr_size(q)
    Q = Matrix{ComplexF64}(LinearAlgebra.I, q.rows, m)
    m > 0 && (Q .-= q.V * (q.T * q.V[1:m, :]'))
    return Q
end

# ‖Y - Q Q' Y‖ from the trailing rows of Q_full' Y (Q_full unitary)
complement_norm(q::IncrementalQR, Y::AbstractMatrix) = LinearAlgebra.norm(view(apply_QH!(q, Matrix{ComplexF64}(Y)), qr_size(q)+1:q.rows, :))

# Leave-one-out residuals of an invertible R: 1/‖row j of R⁻¹‖ (= loo_residuals at full rank)
loo_from_inverse(q::IncrementalQR) = [1 / LinearAlgebra.norm(r) for r in eachrow(q.Rinv)]

# Dense sketch basis with the incremental QR (sketch_strategy = :incremental), the same interface as SketchBasis.
# The columns are stored only through the factorization, relative to the common log scale `shift`
mutable struct IncrementalSketchBasis{TV}
    space::TV                   # ℂ^{D_i} ⊗ X_i
    rows::Int
    threshold::Float64
    loo_strategy::Symbol
    qr::IncrementalQR
    shift::Float64
    rank::Int
end

IncrementalSketchBasis(V; threshold::Real = 1e-13, loo_strategy::Symbol = :prefix) =
    IncrementalSketchBasis(V, bond_dim(V), Float64(threshold), loo_strategy, IncrementalQR(bond_dim(V)), -Inf, 0)

sketch_width(basis::IncrementalSketchBasis) = qr_width(basis.qr)
basis_size(basis::IncrementalSketchBasis) = qr_size(basis.qr)

# Same scale handling and rank as append_columns!(::SketchBasis, …), with an incremental factorization
function append_columns!(basis::IncrementalSketchBasis, Znew::AbstractTensorMap, logs::AbstractVector{Float64})
    old = sketch_width(basis)
    shift = max(basis.shift, maximum(logs))
    scale = old > 0 ? exp(basis.shift - shift) : 1.0
    factors = exp.(logs .- shift)
    (any(iszero, factors) || scale == 0) && throw(DomainError(shift, "sketch column scale exceeds numerical range"))
    basis.shift = shift
    scale == 1 || rescale!(basis.qr, scale)
    append_columns!(basis.qr, dense_block(Znew) .* transpose(factors))
    s = isempty(basis.qr.R) ? Float64[] : svdvals(basis.qr.R)
    basis.rank = (isempty(s) || s[1] == 0) ? 0 : count(>(basis.threshold * s[1]), s)
    return basis
end

# Orthonormal basis as a tensor ℂ^{D_i} ⊗ X_i ← ℂ^r from the matrix columns M (trivial block)
function basis_tensor(basis::IncrementalSketchBasis, M::AbstractMatrix)
    Q = zeros(ComplexF64, basis.space ← trivial_space(spacetype(basis.space), size(M, 2)))
    dense_block(Q) .= M
    return Q
end

#==========================================================================================
 Step 5: error estimate and stopping
==========================================================================================#

# Leave-one-out residuals of a rank-deficient sketch (loo_strategy), residual j = ‖z_j - P_j z_j‖ with P_j the projector
# onto the span of the other columns:
#   :direct    a fresh QR of Z without column j, for every j
#   :prefix    reuses the Householder reflectors of the earlier columns (disorder_itebd's prefix LOO): at holdout j the
#              first j-1 reflectors depend only on columns < j, and a fresh QR of the transformed columns > j completes
#              the projector, so column j never enters it. Falls back to :direct if the factorization is not finite
#   :leverage  the leverage criterion on the SVD of R (loo_residuals below)
function direct_loo_residuals(Z::AbstractMatrix)
    K = size(Z, 2)
    return map(1:K) do j
        other = Matrix(qr(Z[:, [1:j-1; j+1:K]]).Q)
        v = Z[:, j]
        LinearAlgebra.norm(v - other * (other' * v))
    end
end

function prefix_loo_residuals(Z::AbstractMatrix)
    rows, K = size(Z)
    H, τ = LinearAlgebra.LAPACK.geqrf!(Matrix{ComplexF64}(Z[:, 1:K-1]))   # reflectors of the first K-1 columns
    X = Matrix{ComplexF64}(Z)                                    # columns ≥ j after the first j-1 reflectors
    residuals = zeros(K)
    for j in 1:K
        v = X[j:rows, j]
        B = X[j:rows, j+1:K]
        other = size(B, 2) == 0 ? zeros(ComplexF64, length(v), 0) : Matrix(qr(B).Q)
        residuals[j] = LinearAlgebra.norm(v - other * (other' * v))
        (all(isfinite, other) && isfinite(residuals[j])) || throw(DomainError(residuals[j], "nonfinite prefix LOO factorization"))
        if j < K && j <= length(τ)                               # apply reflector j (H_j' = I - conj(τ_j) u u') to the later columns
            u = [one(ComplexF64); H[j+1:rows, j]]
            blk = view(X, j:rows, j+1:K)
            blk .-= conj(τ[j]) .* u .* (u' * blk)
        end
    end
    return residuals
end

function deficient_loo_residuals(Z::AbstractMatrix, R::AbstractMatrix, rank::Int, strategy::Symbol)
    strategy === :leverage && return loo_residuals_matrix(R, rank)
    strategy === :direct && return direct_loo_residuals(Z)
    try
        return prefix_loo_residuals(Z)
    catch err
        (err isa DomainError || err isa LinearAlgebra.LAPACKException) || rethrow()
        return direct_loo_residuals(Z)
    end
end

# Leave-one-out residuals of all columns of R (rank r): residual of column j against the span of the other columns,
# i.e. the fresh-column test ‖v - QQ'v‖ of column j against the basis of the others. Q is an isometry, so these are the
# residuals of the sketch columns. With R = U Σ V' truncated to rank r (V: K × r) the leverage h_j = ‖V[j, :]‖² is the
# diagonal of the projector V V' onto the row space of R (0 ≤ h_j ≤ 1, Σ h_j = r). For independent columns
# ρ_j = |R_KK| after moving column j to the end = 1/‖row j of R⁺‖ (docs, Step 5); with R⁺ = V Σ⁻¹ U':
#   - leverage ‖V[j, :]‖² < 1: e_j is not in the row space, column j is a combination of the others, residual 0
#   - leverage ‖V[j, :]‖² = 1: column j is needed for the span, residual 1/‖Σ⁻¹ V[j, :]'‖ (= 1/‖R^{-†}[:, j]‖ at full rank)
function loo_residuals(R::AbstractTensorMap, rank::Int; leverage_tol::Real = 1e-8)
    _, Σ, Vh = robust_svd_trunc(R; trunc = truncrank(max(rank, 1)))
    V = copy(dense_block(Vh)')                                    # K × r
    σ = diag(dense_block(Σ))
    return [sum(abs2, v) > 1 - leverage_tol ? 1 / LinearAlgebra.norm(v ./ σ) : 0.0 for v in eachrow(V)]
end

# Returns (rank, err, nrm, saturated): numerical rank of the sketch, leave-one-out error estimate, norm estimate,
# and whether Q spans all rows (then err = 0). The cut is accepted when saturated || err <= rtol*nrm
function estimate_error(basis::SketchBasis)
    K = sketch_width(basis)
    nrm = LinearAlgebra.norm(basis.R) / sqrt(K)
    K >= basis.rows && return basis.rank, 0.0, nrm, true
    ρ = basis.rank == K ? loo_residuals(basis.R, basis.rank) :
        deficient_loo_residuals(dense_block(basis.Z), dense_block(basis.R), basis.rank, basis.loo_strategy)
    return basis.rank, LinearAlgebra.norm(ρ) / sqrt(K), nrm, false
end

# Incremental basis: at full rank the residuals come from R⁻¹, otherwise from the SVD of R
function estimate_error(basis::IncrementalSketchBasis)
    K, q = sketch_width(basis), basis.qr
    nrm = LinearAlgebra.norm(q.R) / sqrt(K)
    K >= basis.rows && return basis.rank, 0.0, nrm, true
    ρ = basis.rank == K ? (q.invertible ? loo_from_inverse(q) : loo_residuals_matrix(q.R, basis.rank)) :
        deficient_loo_residuals(q.Z, q.R, basis.rank, basis.loo_strategy)
    return basis.rank, LinearAlgebra.norm(ρ) / sqrt(K), nrm, false
end

# Double check of a rank-deficient sketch with fresh columns: ‖V - QQ'V‖ <= rtol ‖V‖. Returns a Bool.
# The fresh columns are the prefix rows right after the current sketch; they are appended to the basis afterwards,
# so the prefix rows and the sketch columns stay aligned
function fresh_check(store::PrefixStore, basis::Union{SketchBasis, IncrementalSketchBasis}, J::AbstractTensorMap, i::Int; rtol::Real, nfresh::Int = 3)
    K = sketch_width(basis)
    cols = K+1:K+nfresh
    store.width < last(cols) && extend_prefixes!(store, last(cols) - store.width, i)
    V, logs = sketch_columns(store, J, i, cols), store.logs[i][cols]
    Vs = V * DiagonalTensorMap(exp.(logs .- maximum(logs)), domain(V)[1])  # relative scales of the fresh columns
    passed = projection_residual(basis, Vs) <= rtol * LinearAlgebra.norm(Vs)
    append_columns!(basis, V, logs)
    return passed
end

# ‖V - Q Q' V‖ of fresh columns V against the current basis
projection_residual(basis::SketchBasis, V::AbstractTensorMap) = LinearAlgebra.norm(V - basis.Q * (basis.Q' * V))
projection_residual(basis::IncrementalSketchBasis, V::AbstractTensorMap) = complement_norm(basis.qr, dense_block(V))

#==========================================================================================
 Step 6: core and next suffix
==========================================================================================#

# Basis Q: ℂ^{D_i} ⊗ X_i ← ℂ^m to the right-orthonormal MPS core G_i: ℂ^m ⊗ X_i' ← ℂ^{D_i} (m becomes D_{i-1}), by a
# planar transpose: Q'[m; r x₁ … xₙ] → G[m xₙ' … x₁'; r], so the legs of X_i come out in reverse order
function core_from_basis(Q::AbstractTensorMap)
    t = copy(Q')                                                  # ℂ^m ← ℂ^{D_i} ⊗ X_i
    N = numind(t)
    return transpose(t, ((1, N:-1:3...), (2,)))
end

# Orthonormal basis of the numerical range of the sketch: Q itself when R has full row rank, else Q U with U the
# leading rank left singular vectors of R (drops the completion directions of a deficient sketch). At least 1 vector
function trimmed_basis(basis::SketchBasis)
    r = max(basis.rank, 1)
    r == basis_size(basis) && return basis.Q
    U, = robust_svd_trunc(basis.R; trunc = truncrank(r))
    return basis.Q * U
end

function trimmed_basis(basis::IncrementalSketchBasis)
    r = max(basis.rank, 1)
    Q = explicit_Q(basis.qr)
    r == basis_size(basis) && return basis_tensor(basis, Q)
    U = svd(basis.qr.R).U
    return basis_tensor(basis, Q * U[:, 1:r])
end

# Next suffix S_{i-1} = J Q: V_i ← ℂ^m
next_suffix(J::AbstractTensorMap, Q::AbstractTensorMap) = J * Q

#==========================================================================================
 Steps 1-6 for one cut, and the sweep
==========================================================================================#

# One cut i (also the first cut i = L, where S = 1: R_L ← ℂ^1): J = apply_suffix(P, i, S), sketch adaptively
# up to cap until the error target rtol is met, and return (G_i, S_{i-1}, final sketch width, target met).
# The sketch starts at 2 columns, or at 4/5 of the final width κ of this cut in the previous time step (warm start)
function compress_cut!(P::Source, store::PrefixStore, S::AbstractTensorMap, i::Int; rtol::Real, cap::Int,
                       rank_threshold::Real = 1e-13, previous_width = nothing, sketch_strategy::Symbol = :incremental,
                       loo_strategy::Symbol = :prefix, to::TimerOutput = TimerOutput())
    @timeit to "contract_suffix" J = apply_suffix(P, i, S)
    basis = sketch_strategy === :incremental ? IncrementalSketchBasis(domain(J); threshold = rank_threshold, loo_strategy = loo_strategy) :
                                               SketchBasis(domain(J); threshold = rank_threshold, loo_strategy = loo_strategy)
    k0 = isnothing(previous_width) ? 2 : min(basis.rows, max(2, (4 * previous_width) ÷ 5))
    k = min(k0, cap)
    while true
        store.width < k && @timeit to "extend_prefixes" extend_prefixes!(store, k - store.width, i)
        K = sketch_width(basis)
        if K < k
            @timeit to "sketch" Z = sketch_columns(store, J, i, K+1:k)
            @timeit to "qr_update" append_columns!(basis, Z, store.logs[i][K+1:k])
        end
        @timeit to "estimates" rank, err, nrm, saturated = estimate_error(basis)
        met = saturated || err <= rtol * nrm
        if met && !saturated && rank < sketch_width(basis)       # deficient sketch: double check with fresh columns
            met = @timeit to "fresh_check" fresh_check(store, basis, J, i; rtol = rtol)
            k = sketch_width(basis)
        end
        if met || k >= cap
            Q = trimmed_basis(basis)
            @timeit to "project" S = next_suffix(J, Q)
            return core_from_basis(Q), S, sketch_width(basis), met
        end
        k = min(k + max(3, k ÷ 4), cap)                          # geometric growth: few, wide blocks
    end
end

# Right-to-left sweep over the cuts i = L..2, first core G_1 = J_1, optional rounding (Step 7).
# previous_widths[i-1] is the final sketch width of cut i in the previous call (warm start), or nothing.
# sketch_strategy: :incremental (Householder QR updated column by column, IncrementalQR) or :recompute (refactorized).
# loo_strategy: leave-one-out residuals of a rank-deficient sketch, :prefix, :direct or :leverage (deficient_loo_residuals).
# prefix_storage: :dense or :sparse (checkpoints every checkpoint_interval sites, PrefixStore); graded prefixes are dense.
# Returns (cores, info) with info (pre_round_ranks, sketch_widths, target_met, cap_unmet, rounding_error, rounding_met)
function run_src(P::Source, rng::AbstractRNG; rtol::Real, sketch_cap::Int, rank_threshold::Real = 1e-13,
                 round_rank = nothing, round_tol::Real = 0.0, previous_widths = nothing, sketch_strategy::Symbol = :incremental,
                 loo_strategy::Symbol = :prefix, prefix_storage::Symbol = :dense, checkpoint_interval::Int = 16,
                 to::TimerOutput = TimerOutput())
    sketch_strategy in (:incremental, :recompute) || throw(ArgumentError("sketch_strategy should be :incremental or :recompute"))
    loo_strategy in (:prefix, :direct, :leverage) || throw(ArgumentError("loo_strategy should be :prefix, :direct or :leverage"))
    L = length(P)
    cap = max(sketch_cap, 2)
    graded = P isa PhysicalSource && is_graded(P)          # charge-resolved sketch (FiniteSRCGraded.jl)
    store = graded ? GradedPrefixStore(P, rng) : PrefixStore(P, rng; storage = prefix_storage, interval = checkpoint_interval)
    cores = Vector{AbstractTensorMap}(undef, L)
    widths, met = graded ? Vector{Any}(undef, L-1) : zeros(Int, L-1), trues(L-1)
    S = ones(ComplexF64, right_space(P, L) ← oneunit(source_spacetype(P)))   # R_L is one-dimensional
    for i in L:-1:2
        previous_width = isnothing(previous_widths) ? nothing : previous_widths[i-1]
        cores[i], S, widths[i-1], met[i-1] = compress_cut!(P, store, S, i; rtol = rtol, cap = cap, rank_threshold = rank_threshold,
                                                           previous_width = previous_width, sketch_strategy = sketch_strategy,
                                                           loo_strategy = loo_strategy, to = to)
        graded ? (store.C[i] = nothing) : release_prefix!(store, i)   # later cuts never use the prefixes of site i
    end
    J1 = isomorphism(ComplexF64, oneunit(source_spacetype(P)), left_space(P, 1)) * apply_suffix(P, 1, S)   # 1 ← X_1 ⊗ ℂ^{D_1}, V_1 is one-dimensional
    cores[1] = core_from_basis(copy(J1'))
    cores = [c for c in cores]                                    # concrete element type
    pre_round_ranks = [bond_dim(domain(c)) for c in cores[1:L-1]]

    rounding_error, rounding_met = 0.0, true
    isnothing(round_rank) || (@timeit to "round" (rounding_error, rounding_met) = round_cores!(cores, round_rank, round_tol))
    info = (pre_round_ranks = pre_round_ranks, sketch_widths = widths, target_met = all(met), cap_unmet = count(!, met),
            rounding_error = rounding_error, rounding_met = rounding_met)
    return cores, info
end

#==========================================================================================
 Step 7: rounding and entry points
==========================================================================================#

# Contract M: ℂ^k ← ℂ^{D_{i-1}} into the left virtual leg of the MPS core c: ℂ^{D_{i-1}} ⊗ X_i' ← ℂ^{D_i}
function absorb_left(M::AbstractTensorMap, c::AbstractTensorMap)
    N = numind(c)
    return repartition(M * repartition(c, 1), N - 1)
end

# Left-to-right SVD rounding of right-orthonormal cores (core 1 carries the norm) to at most max_rank = D_max, with total
# relative error tol (budget tol‖Ψ‖/√(L-1) per cut). Returns (relative rounding error, error <= tol)
function round_cores!(cores::Vector, max_rank::Int, tol::Real)
    total = LinearAlgebra.norm(cores[1])
    budget = tol * total / sqrt(max(1, length(cores) - 1))
    errors = zeros(length(cores) - 1)
    for i in 1:length(cores)-1
        U, Σ, Vh, errors[i] = robust_svd_trunc(cores[i]; trunc = truncrank(max_rank) & truncerror(; atol = budget))
        cores[i] = U
        cores[i+1] = absorb_left(Σ * Vh, cores[i+1])
    end
    err = LinearAlgebra.norm(errors) / total
    return err, err <= tol
end

# √P(w) Z(w) of W ψ for the MPO layers Ws[i][u], without forming W ψ
function src_partition(ψ::FiniteDisorderMPS, Ws::Vector{<:Vector{<:AbstractMPOTensor}}; max_rank::Int, rtol::Real = 1e-10,
                       rank_threshold::Real = 1e-13, sketch_strategy::Symbol = :incremental, loo_strategy::Symbol = :prefix, prefix_storage::Symbol = :dense, checkpoint_interval::Int = 16,
                       rng::AbstractRNG = Random.default_rng(), to::TimerOutput = TimerOutput())
    any(p -> any(<=(0), p), ψ.ps) && throw(ArgumentError("SRC requires strictly positive disorder probabilities"))
    @timeit to "product_setup" begin
        A, la = rescale_layers(ψ.opp)
        W, lw = rescale_layers(Ws)
        P = PartitionSource(A, W, [sqrt.(p) for p in ψ.ps])
    end
    cores, info = run_src(P, rng; rtol = rtol, sketch_cap = max_rank, rank_threshold = rank_threshold, sketch_strategy = sketch_strategy,
                          loo_strategy = loo_strategy, prefix_storage = prefix_storage, checkpoint_interval = checkpoint_interval, to = to)
    return ScalarPartition(cores, 2 * (la + lw), ψ.ps), info   # ket and bra both carry the scales
end

# √P(w) Z(w) of the evolved state Us ψ, without forming Us ψ.
# Returns (ScalarPartition(cores, log_scale, ps), info); exp(log_scale) cores[1][:, w₁, :] ⋯ cores[L][:, w_L, :] = √P(w) Z(w)
src_partition(ψ::FiniteDisorderMPS, Us::FiniteDisorderMPO; kwargs...) = src_partition(ψ, Us.opp; kwargs...)

# √P(w) Z(w) of ψ itself
src_partition(ψ::FiniteDisorderMPS; kwargs...) = src_partition(ψ, identity_layers(ψ); kwargs...)

# √P(w) ⟨ψ_w|H_w|ψ_w⟩ for an MPO H with the disorder sectors of ψ (e.g. H₁ of the implicit ITE), without forming H ψ.
# Returns (ScalarPartition, info); round_rank (nothing: no rounding) and round_tol as in run_src
function src_energy(ψ::FiniteDisorderMPS, H::FiniteDisorderMPO; max_rank::Int, rtol::Real = 1e-10, rank_threshold::Real = 1e-13,
                    round_rank = nothing, round_tol::Real = 0.0, sketch_strategy::Symbol = :incremental, loo_strategy::Symbol = :prefix,
                    prefix_storage::Symbol = :dense, checkpoint_interval::Int = 16,
                    rng::AbstractRNG = Random.default_rng(), to::TimerOutput = TimerOutput())
    any(p -> any(<=(0), p), ψ.ps) && throw(ArgumentError("SRC requires strictly positive disorder probabilities"))
    length(H.opp) == length(ψ) || throw(ArgumentError("ψ and H should have the same length"))
    @timeit to "product_setup" begin
        A, la = rescale_layers(ψ.opp)
        Hl, lh = rescale_layers(H.opp)
        P = EnergySource(A, Hl, [sqrt.(p) for p in ψ.ps])
    end
    cores, info = run_src(P, rng; rtol = rtol, sketch_cap = max_rank, rank_threshold = rank_threshold, round_rank = round_rank,
                          round_tol = round_tol, sketch_strategy = sketch_strategy, loo_strategy = loo_strategy,
                          prefix_storage = prefix_storage, checkpoint_interval = checkpoint_interval, to = to)
    return ScalarPartition(cores, 2 * la + lh, ψ.ps), info   # ket and bra carry the state scale
end

# Sector matrices and log scale of a scalar tensor train (each site divided by its largest entry)
scalar_layers(Z::ScalarPartition) = sector_matrices(Z)
function scalar_layers(F::FiniteDisorderFilter)
    f, lf = rescale_layers(F.opp)
    return f, lf + F.log_scale
end

# The Hadamard product a(w) b(w) of two scalar tensor trains, compressed by SRC (sketch up to max_rank, then rounded to
# round_rank). a carries the prior weight √P(w) (a ScalarPartition, e.g. src_energy), b is unweighted (e.g. a
# FiniteDisorderFilter, or a ScalarPartition whose weight is meant to multiply in). Returns (ScalarPartition, info)
function src_scalar_pair(a::ScalarPartition, b::Union{ScalarPartition, FiniteDisorderFilter}; max_rank::Int, rtol::Real = 1e-12,
                         rank_threshold::Real = 1e-13, round_rank = nothing, round_tol::Real = 0.0,
                         sketch_strategy::Symbol = :incremental, loo_strategy::Symbol = :prefix,
                         rng::AbstractRNG = Random.default_rng(), to::TimerOutput = TimerOutput())
    length(a) == length(b) || throw(ArgumentError("a and b should have the same length"))
    num_sectors(Z::ScalarPartition, i) = length(Z.ps[i])
    num_sectors(F::FiniteDisorderFilter, i) = length(F[i])
    all(i -> num_sectors(a, i) == num_sectors(b, i), 1:length(a)) || throw(ArgumentError("a and b should have the same disorder sectors"))
    @timeit to "product_setup" begin
        ga, la = scalar_layers(a)
        gb, lb = scalar_layers(b)
        P = PairSource(ga, gb, [ones(length(p)) for p in a.ps])
    end
    cores, info = run_src(P, rng; rtol = rtol, sketch_cap = max_rank, rank_threshold = rank_threshold, round_rank = round_rank,
                          round_tol = round_tol, sketch_strategy = sketch_strategy, loo_strategy = loo_strategy, to = to)
    return ScalarPartition(cores, la + lb, a.ps), info
end

# Compress f ⊙ (Us ψ) with SRC followed by rounding to at most maxD, without forming Us ψ.
# Returns (FiniteDisorderMPS, info), unweighted (the √p_u are divided out again) and with the absolute scale restored.
# previous_widths = info.sketch_widths of the previous call starts every cut near its previous width (warm start)
function src_compress(ψ::FiniteDisorderMPS, Us::FiniteDisorderMPO, F::FiniteDisorderFilter; maxD::Int, rtol::Real = 1e-11,
                      sketch_cap::Int = 128, rank_threshold::Real = 1e-13, round_tol::Real = 1e-10, previous_widths = nothing,
                      sketch_strategy::Symbol = :incremental, loo_strategy::Symbol = :prefix, prefix_storage::Symbol = :dense, checkpoint_interval::Int = 16,
                      rng::AbstractRNG = Random.default_rng(), to::TimerOutput = TimerOutput())
    any(p -> any(<=(0), p), ψ.ps) && throw(ArgumentError("SRC requires strictly positive disorder probabilities"))
    L = length(ψ)
    (length(Us.opp) == L == length(F.opp)) || throw(ArgumentError("ψ, Us and F should have the same length"))
    @timeit to "product_setup" begin
        A, la = rescale_layers(ψ.opp)
        W, lw = rescale_layers(Us.opp)
        f, lf = rescale_layers(F.opp)
        P = PhysicalSource(A, W, f, [sqrt.(p) for p in ψ.ps])
    end
    cores, info = run_src(P, rng; rtol = rtol, sketch_cap = sketch_cap, rank_threshold = rank_threshold, round_rank = maxD,
                          round_tol = round_tol, previous_widths = previous_widths, sketch_strategy = sketch_strategy,
                          loo_strategy = loo_strategy, prefix_storage = prefix_storage, checkpoint_interval = checkpoint_interval, to = to)

    # Sector u of the core c: ℂ^{D_{i-1}} ⊗ (ℂ^{q_i})' ⊗ ℂ^d ← ℂ^{D_i} is the MPS tensor ℂ^{D_{i-1}} ⊗ ℂ^d ← ℂ^{D_i}; the absolute scale is
    # spread evenly over the sites and the weight √p_u is divided out
    factor = exp((la + lw + lf + F.log_scale) / L)
    (isfinite(factor) && factor > 0) || throw(DomainError(factor, "absolute SRC scale cannot be materialized"))
    @timeit to "materialize" opp = map(enumerate(cores)) do (i, c)
        q = length(ψ.ps[i])
        map(1:q) do u
            e = basis_ket(spacetype(c), q, u)   # basis ket of sector u
            @plansor cu[r s; q] := c[r x s; q] * e[x]
            cu * (factor / sqrt(ψ.ps[i][u]))
        end
    end
    return FiniteDisorderMPS(opp, ψ.ps, ψ.sectors), info
end
