# Shared helpers: the algorithm supertype, the finalizer of a ground-state run, robust SVDs and space-generic helpers

abstract type AbstractAlgorithm end

# Function f!(ψ, Hs) called after every step of a ground-state algorithm, its results (of type E) are collected
struct Finalizer
    E::Type
    f!::Function

    function Finalizer(E::Type, f::Function)
        return new(E, f)
    end
end

# svd_trunc with the default algorithm (LAPACK divide-and-conquer, gesdd), falling back to the slower but more robust
# QR iteration (gesvd) when gesdd does not converge (LAPACKException). A matrix with NaN/Inf entries is not retried:
# that is an upstream problem, reported as such.
# A tensor on a GPU: below gpu_svd_min_dim (the smaller matrix dimension) the SVD runs on a CPU copy, where it is
# faster; above it cuSOLVER's QR iteration (MatrixAlgebraKit's GPU default), retried on a CPU copy if it does not converge
# (cuSOLVER also throws a LAPACKException). The factors come back on the storage of A
function robust_svd_trunc(A::AbstractTensorMap; kwargs...)
    if !(TensorKit.storagetype(A) <: Array)
        min(dim(codomain(A)), dim(domain(A))) < gpu_svd_min_dim[] && return svd_trunc_on_cpu(A; kwargs...)
        try
            alg = gpu_svd_alg[]
            return isnothing(alg) ? svd_trunc(A; kwargs...) : svd_trunc(A; alg, kwargs...)
        catch e
            e isa LinearAlgebra.LAPACKException || rethrow()
            @warn "cuSOLVER SVD did not converge ($(sprint(showerror, e))), retrying on the CPU" maxlog = 10
            return svd_trunc_on_cpu(A; kwargs...)
        end
    end
    return svd_with_fallback(A) do alg
        isnothing(alg) ? svd_trunc(A; kwargs...) : svd_trunc(A; alg, kwargs...)
    end
end

# Smallest matrix dimension (min of dim(codomain), dim(domain)) of a GPU tensor whose SVD runs on the GPU; smaller ones
# run on a CPU copy. Default 0: every SVD on the GPU. An isolated split SVD at D = 64 takes ~9 ms with cuSOLVER (every
# algorithm of it) against ~3 ms with LAPACK, but in the linear step on an H100 (golden chain, L = 48 and 96, D = 64 and
# 128) the step was equally fast with the split SVDs on the CPU, within the spread of repeated runs
# (docs/gpu-plan.md, Phase 3). Tune with DisorderKit.gpu_svd_min_dim[] = n
const gpu_svd_min_dim = Ref(0)

# The cuSOLVER algorithm of the SVDs on the GPU (nothing: MatrixAlgebraKit's default, CUSOLVER_QRIteration, i.e. gesvd),
# e.g. DisorderKit.gpu_svd_alg[] = MatrixAlgebraKit.CUSOLVER_Jacobi()
const gpu_svd_alg = Ref{Any}(nothing)

function svd_trunc_on_cpu(A::AbstractTensorMap; kwargs...)
    U, S, Vh, ϵ = robust_svd_trunc(to_cpu(A); kwargs...)
    return on_storage_of(A, U), on_storage_of(A, S), on_storage_of(A, Vh), ϵ
end

# f(nothing) runs the SVD with the default algorithm, f(alg) with alg; see robust_svd_trunc
function svd_with_fallback(f, A::AbstractTensorMap)
    try
        return f(nothing)
    catch e
        e isa LinearAlgebra.LAPACKException || rethrow()
        all(((_, b),) -> all(isfinite, b), blocks(A)) ||
            throw(DomainError(A, "SVD of a matrix with non-finite entries (NaN or Inf)"))
        @warn "gesdd did not converge ($(sprint(showerror, e))), retrying the SVD with QR iteration" maxlog = 10
        return f(LAPACK_QRIteration())
    end
end

#==========================================================================================
 Space-generic helpers: the same code runs on ComplexSpace (no symmetry) and on graded spaces of any sector type
 (abelian such as U₁, non-abelian such as SU₂, anyonic such as Fibonacci)
==========================================================================================#

# Integer size of a (bond) space for diagnostics and caps: the dimension dim(V) when it is an integer (groups), the number
# of multiplets Σ_c n_c otherwise (anyons have irrational quantum dimensions, e.g. dim(τ) = φ for Fibonacci)
function bond_dim(V::Union{ElementarySpace, ProductSpace})
    d = dim(V)
    return d isa Integer ? Int(d) : Int(sum(c -> dim(fuse(V), c), sectors(fuse(V)); init = 0))
end

# Whether dense arrays (convert(Array, t)) represent tensors of sector type I faithfully: groups with bosonic braiding,
# which have fusion tensors (Trivial, U₁, SU₂, Z_N, …), not fermions or anyons
dense_supported(::Type{I}) where {I<:Sector} = BraidingStyle(I) isa Bosonic && I <: Union{Trivial, AbstractIrrep}
dense_supported(t::AbstractTensorMap) = dense_supported(sectortype(t))

# Space of n dimensions in the trivial sector of the space type S: ℂ^n for ComplexSpace, S(unit => n) for a graded space.
# Disorder-only objects (partition function, filter, sketch rows of the partition) carry no charge and live on these
trivial_space(::Type{ComplexSpace}, n::Integer) = ℂ^n
trivial_space(::Type{S}, n::Integer) where {S<:GradedSpace} = S(one(sectortype(S)) => n)
trivial_space(V::ElementarySpace, n::Integer) = trivial_space(typeof(V), n)
trivial_space(t::AbstractTensorMap, n::Integer) = trivial_space(spacetype(t), n)

# Block of the trivial sector (the whole data for a ComplexSpace tensor)
dense_block(t::AbstractTensorMap) = block(t, one(sectortype(t)))

# Tensor with the dense data `data` (codomain legs first, every leg fastest-first) between trivial-sector spaces of the
# space type S, e.g. trivial_tensor(M, S, (m,), (n,)) : trivial_space(S, m) ← trivial_space(S, n). Unlike
# TensorMap(data, V), this does not need fusion tensors, so it works for every sector type (also anyons).
# With `like`, the tensor gets the storage (CPU or GPU) of that tensor
function trivial_tensor(data::AbstractArray, S::Type{<:ElementarySpace}, cod::Tuple, dom::Tuple = (); like = nothing)
    V = ProductSpace{S, length(cod)}(map(n -> trivial_space(S, n), cod)) ← ProductSpace{S, length(dom)}(map(n -> trivial_space(S, n), dom))
    t = zeros(promote_type(eltype(data), TensorKit.sectorscalartype(sectortype(S))), V)   # complex for anyons
    dense_block(t) .= reshape(data, prod(cod; init = 1), prod(dom; init = 1))
    return isnothing(like) ? t : on_storage_of(like, t)
end

#==========================================================================================
 Storage of the tensor data: CPU (Vector) or GPU (e.g. CuVector, after Adapt.adapt(CuArray, ψ))
==========================================================================================#

# New tensors take the storage of a reference tensor of the computation (`like`), so the same code runs on the CPU and
# on a GPU. storage(like, T) is that storage type with scalar type T; TensorKit's zeros, ones, id and isomorphism accept
# it in place of T, e.g. ones(storage(A, ComplexF64), V) instead of ones(ComplexF64, V)
storage(like::AbstractTensorMap, ::Type{T} = scalartype(like)) where {T<:Number} = TensorKit.similarstoragetype(like, T)

# t with the storage of `like` (t itself if it has it already), e.g. a small tensor built on the CPU from plain arrays
function on_storage_of(like::AbstractTensorMap, t::AbstractTensorMap)
    TensorKit.storagetype(t) == storage(like, scalartype(t)) && return t
    return copy!(similar(like, scalartype(t), space(t)), t)
end

function on_storage_of(like::AbstractTensorMap, d::DiagonalTensorMap)
    T = scalartype(d)
    TensorKit.storagetype(d) == storage(like, T) && return d
    return DiagonalTensorMap(copyto!(storage(like, T)(undef, length(d.data)), d.data), d.domain)
end

# A copy of x (a tensor or a DisorderKit container) with all data on the CPU, e.g. before writing it to a file
to_cpu(x) = Adapt.adapt(Array, x)

# Allocator for the temporaries of a contraction (@plansor allocator = ...) on the storage of `like`. With the default
# allocator every permuted copy and intermediate of a contraction is garbage-collected memory (one application of the
# local operator of the implicit step allocates ~4 MB for a 45 kB Θ), and the garbage collector then takes a third of a
# run. ManualAllocator (CPU) puts the temporaries in malloc'd memory freed when the contraction ends; CUDAAllocator
# (GPU, defined once CUDA.jl is loaded) frees them eagerly instead of by finalizers at the next collection. The results
# are ordinary tensors either way. use_contraction_allocators[] = false falls back to the default allocator everywhere
const use_contraction_allocators = Ref(true)

contraction_allocator(like::AbstractTensorMap) = contraction_allocator(TensorKit.storagetype(like))
function contraction_allocator(::Type{A}) where {A<:AbstractArray}
    use_contraction_allocators[] || return TensorKit.TensorOperations.DefaultAllocator()
    A <: Array && return TensorKit.TensorOperations.ManualAllocator()
    Base.typename(A).name === :CuArray && return TensorKit.TensorOperations.CUDAAllocator()
    return TensorKit.TensorOperations.DefaultAllocator()
end

# [f(u) for u in us], with one task per element when Julia has several threads (the q disorder sectors of a site are
# independent contractions of the same size). The results come back in the order of us, so callers that combine them
# serially get the same result for every thread count
function sector_map(f, us)
    (Threads.nthreads() > 1 && length(us) > 1) || return map(f, us)
    return fetch.([Threads.@spawn f(u) for u in us])
end

# Basis ket e_u of ℂ^q (trivial sector of the space type S), with the storage of `like` if given
basis_ket(S::Type{<:ElementarySpace}, q::Int, u::Int, T::Type = Float64; like = nothing) =
    trivial_tensor(T[j == u ? 1 : 0 for j in 1:q], S, (q,); like)

# Basis order of a graded space with multiplicity one sectors: the natural basis state k has sector charges[k], and
# TensorKit orders the basis by sector (for U₁: 0, 1, -1, 2, -2, …). Returns p with TensorKit basis state j = natural
# basis state p[j], so that data[p, p] is a natural operator in the TensorKit order
function basis_order(V::ElementarySpace, charges::AbstractVector{<:Sector})
    order = Int[]
    for c in sectors(V)
        idx = findall(==(c), charges)
        length(idx) == dim(V, c) || throw(ArgumentError("charges do not match the space $V in sector $c"))
        append!(order, idx)
    end
    return order
end
