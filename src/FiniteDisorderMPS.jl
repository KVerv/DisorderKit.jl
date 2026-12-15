# Convention virtual, physical ← virtual

# Finite (open boundary) DisorderMPS of length L
# opp[i][p] is the MPS tensor at site i for disorder sector p, with probability ps[i][p]. Every site has its own sectors:
# sectors[i][p] is the Hamiltonian sector (index into Hs.Ds, Hs.Ls, Hs.Rs) of sector p on site i
struct FiniteDisorderMPS{T<:AbstractMPSTensor}
    opp::Vector{Vector{T}}
    ps::Vector{Vector{Float64}}
    sectors::Vector{Vector{Int}}
    function FiniteDisorderMPS(opp::Vector{Vector{T}}, ps::Vector{<:Vector{<:Real}}, sectors::Vector{<:Vector{<:Integer}}) where {T<:AbstractMPSTensor}
        (length(opp) == length(ps) == length(sectors)) || throw(ArgumentError("opp, ps and sectors should have the same length"))
        all(length(opp[i]) == length(ps[i]) == length(sectors[i]) for i in eachindex(opp)) || throw(ArgumentError("opp, ps and sectors should have the same number of sectors on every site"))
        return new{T}(opp, ps, sectors)
    end
end

# The same state with its tensors moved by Adapt, e.g. adapt(CuArray, ψ) to a GPU and to_cpu(ψ) back
Adapt.adapt_structure(to, ψ::FiniteDisorderMPS) = FiniteDisorderMPS([[Adapt.adapt(to, A) for A in o] for o in ψ.opp], ψ.ps, ψ.sectors)

# Disorder sectors of every site of a chain of length L for the Hamiltonian sectors of Hs with probabilities ps.
# The coupling of bond (i, i+1) is set by the sector of site i, so the last site has no coupling: the sectors with the same
# on-site term are merged there into one sector with the summed (marginal) probability. Returns (site ps, site sectors)
function site_sectors(Hs::DisorderMPOHam, ps::Vector{<:Real}, L::Int)
    length(ps) == length(Hs.Ds) || throw(ArgumentError("ps should have one probability per sector of Hs"))
    reps, ps_last = Int[], Float64[]
    for p in eachindex(ps)
        k = findfirst(r -> Hs.Ds[r] ≈ Hs.Ds[p], reps)
        if isnothing(k)
            push!(reps, p)
            push!(ps_last, ps[p])
        else
            ps_last[k] += ps[p]
        end
    end
    site_ps = [i < L ? collect(Float64, ps) : ps_last for i in 1:L]
    sectors = [i < L ? collect(eachindex(ps)) : reps for i in 1:L]
    return site_ps, sectors
end

function FiniteDisorderMPS(Hs::DisorderMPOHam, ps::Vector{<:Real}, L::Int, D_phys::Int, D::Int; kwargs...)
    return FiniteDisorderMPS(site_sectors(Hs, ps, L)..., D_phys, D; kwargs...)
end

function FiniteDisorderMPS(ps::Vector{<:Vector{<:Real}}, sectors::Vector{<:Vector{<:Integer}}, D_phys::Int, D::Int; T=ComplexF64, zero_variance::Bool=false)
    L = length(ps)
    # Bond dimensions, capped by the maximal dimension allowed by the open boundaries
    Ds = ones(Int, L+1)
    for i in 2:L
        Ds[i] = min(D, Ds[i-1]*D_phys)
    end
    for i in L:-1:2
        Ds[i] = min(Ds[i], Ds[i+1]*D_phys)
    end

    opp = map(1:L) do i
        if zero_variance
            Q, _ = qr_compact(rand(T, ℂ^Ds[i]⊗ℂ^D_phys, ℂ^Ds[i+1]))
            [Q for _ in ps[i]]
        else
            [first(qr_compact(rand(T, ℂ^Ds[i]⊗ℂ^D_phys, ℂ^Ds[i+1]))) for _ in ps[i]]
        end
    end
    return FiniteDisorderMPS(opp, ps, sectors)
end

# The same state ψ (an MPSKit FiniteMPS, on any space type) in every disorder sector of site_sectors(Hs, ps, L), in
# right-canonical form with the norm on the first site, so every conditional state ψ_w is ψ/‖ψ‖ (Z(w) = 1 for every word).
# A generic start for the normalized ITE, e.g. FiniteMPS(randn, ComplexF64, L, P, Vmax) for a random state on graded spaces
function FiniteDisorderMPS(ψ::FiniteMPS, Hs::DisorderMPOHam, ps::Vector{<:Real})
    L = length(ψ)
    site_ps, sectors = site_sectors(Hs, ps, L)
    tensors = [i == 1 ? ψ.AC[1] / LinearAlgebra.norm(ψ.AC[1]) : ψ.AR[i] for i in 1:L]
    return FiniteDisorderMPS([[tensors[i] for _ in site_ps[i]] for i in 1:L], site_ps, sectors)
end

# Same disorder sectors (and probabilities) on every site
same_sectors(ρ1::FiniteDisorderMPS, ρ2::FiniteDisorderMPS) = (ρ1.sectors == ρ2.sectors) && (ρ1.ps == ρ2.ps)

# Number of Hamiltonian sectors the site sectors of ρ refer to
num_hamiltonian_sectors(ρ::FiniteDisorderMPS) = maximum(maximum, ρ.sectors)

Base.getindex(ρ::FiniteDisorderMPS, i::Int) = ρ.opp[i]
Base.getindex(ρ::FiniteDisorderMPS, i::Int, p::Int) = ρ.opp[i][p]
Base.size(ρ::FiniteDisorderMPS) = size(ρ.opp)
Base.length(ρ::FiniteDisorderMPS) = length(ρ.opp)
Base.eachindex(ρ::FiniteDisorderMPS) = 1:length(ρ.opp)
Base.iterate(ρ::FiniteDisorderMPS, i=1) = (i > length(ρ.opp)) ? nothing : (ρ[i], i + 1)

function rescale(ρ::FiniteDisorderMPS, α::Number)
    opp = [Ws*α for Ws in ρ.opp]
    return FiniteDisorderMPS(opp, ρ.ps, ρ.sectors)
end

# Construct application left transfer matrix at site i: v*T -> v
function transfer_left(ρ::FiniteDisorderMPS, i::Int)
    function ftransfer(vl)
        v = zeros(ComplexF64, space(ρ[i,1],3)', space(ρ[i,1],3)')
        for (p,W) in enumerate(ρ[i])
            @plansor vp[-2; -1] := W[1 3; -1] * conj(W[2 3; -2]) * vl[2; 1]
            v += ρ.ps[i][p]*vp
        end
        return v
    end
    return ftransfer
end

# Construct application right transfer matrix at site i: T*v -> v
function transfer_right(ρ::FiniteDisorderMPS, i::Int)
    function ftransfer(vr)
        v = zeros(ComplexF64, space(ρ[i,1],1), space(ρ[i,1],1))
        for (p,W) in enumerate(ρ[i])
            @plansor vp[-1; -2] := W[-1 3; 1] * conj(W[-2 3; 2]) * vr[1; 2]
            v += ρ.ps[i][p]*vp
        end
        return v
    end
    return ftransfer
end

# Left environments on every bond: Els[k+1] lives on the bond between site k and k+1 (k = 0..L)
function left_environments(ρ::FiniteDisorderMPS)
    # Built without mutation so that Zygote can differentiate through it
    Els = [id(ComplexF64, space(ρ[1,1], 1))]
    for i in 1:length(ρ)
        Els = vcat(Els, [transfer_left(ρ, i)(Els[end])])
    end
    return Els
end

# Right environments on every bond: Ers[k+1] lives on the bond between site k and k+1 (k = 0..L)
function right_environments(ρ::FiniteDisorderMPS)
    # Built without mutation so that Zygote can differentiate through it
    L = length(ρ)
    Ers = [id(ComplexF64, space(ρ[L,1], 3)')]
    for i in L:-1:1
        Ers = vcat([transfer_right(ρ, i)(Ers[1])], Ers)
    end
    return Ers
end

function environments(ρ::FiniteDisorderMPS)
    return left_environments(ρ), right_environments(ρ)
end

# Compute the norm of a FiniteDisorderMPS
function norm(ρ::FiniteDisorderMPS)
    Ers = right_environments(ρ)

    N = tr(Ers[1])
    imag(N) < 1e-4 || @warn("Norm has imaginary part: N = $N")
    N = real.(N)
    return N
end

# Total energy Σ_w P(w) ⟨ψ_w|H_w|ψ_w⟩ / Σ_w P(w) ⟨ψ_w|ψ_w⟩ of a FiniteDisorderMPS with respect to a DisorderMPOHam,
# from its finite Hamiltonian MPO (FiniteHamiltonianMPO.jl), so every term of the Jordan form (also A ≠ 0) is included
function energy(ρ::FiniteDisorderMPS, Hs::DisorderMPOHam)
    E = mpo_expectation(ρ, finite_hamiltonian_mpo(Hs, ρ.sectors))
    abs(imag(E)) < 1e-4 || @warn("Energy has imaginary part: E = $E")
    return real(E)
end

function energy_density(ρ::FiniteDisorderMPS, Hs::DisorderMPOHam)
    return energy(ρ, Hs)/length(ρ)
end

# Expectation value of a local operator O at site i
function expectation_value(ρ::FiniteDisorderMPS, O::AbstractBondTensor, i::Int)
    Os = fill(O, num_hamiltonian_sectors(ρ))

    return expectation_value(ρ, Os, i)
end

# Exact disorder averages (no sampling) of on-site operators from the disorder-averaged transfer matrices:
#   expectation_value: Σ_w P(w) ⟨ψ_w|O_i|ψ_w⟩ / Σ_w P(w) ⟨ψ_w|ψ_w⟩,   correlator: the same for O1_i O2_j.
# This is the plain disorder average 𝔼_w[⟨O⟩_w] when every conditional state ψ_w is normalized (as the normalized ITE
# keeps them); otherwise the words are weighted by their norms Z(w). Per-realization quantities, and averages of
# nonlinear functions of them (variances, entropies), are in ConditionalObservables.jl
#
# Expectation value of a local disorder operator at site i, Os[s] is the operator of Hamiltonian sector s
function expectation_value(ρ::FiniteDisorderMPS, Os::Vector{<:AbstractBondTensor}, i::Int)
    ls, rs = environments(ρ)
    O = _expectation_value(ρ, Os, i, ls[i], rs[i+1])
    N = tr(ls[i+1] * rs[i+1])
    return real(O / N)
end

# Unnormalized disorder average of Os at site i between the environments l and r
function _expectation_value(ρ::FiniteDisorderMPS, Os::Vector{<:AbstractBondTensor}, i::Int, l, r)
    O = 0
    for (p, W) in enumerate(ρ[i])
        @plansor Op = l[4; 1] * W[1 3; 5] * Os[ρ.sectors[i][p]][2; 3] * conj(W[4 2; 6]) * r[5; 6]
        O += ρ.ps[i][p]*Op
    end
    return O
end

# Expectation value of a local (disorder) operator on every site
function expectation_value(ρ::FiniteDisorderMPS, O::AbstractBondTensor)
    Os = fill(O, num_hamiltonian_sectors(ρ))

    return expectation_value(ρ, Os)
end

function expectation_value(ρ::FiniteDisorderMPS, Os::Vector{<:AbstractBondTensor})
    return [expectation_value(ρ, Os, i) for i in 1:length(ρ)]
end


# Exact disorder average Σ_w P(w) ⟨ψ_w|O₁O₂⋯O_L|ψ_w⟩ / Σ_w P(w) ⟨ψ_w|ψ_w⟩ of the product of O over all sites (O without
# charge). With O = X for the RTFIM this is the parity ∏ᵢ Xᵢ. For normalized conditional states it equals 1 only if every ψ_w
# is even, so 1 - parity measures the symmetry breaking of a run without Z₂ tensors
function product_expectation_value(ρ::FiniteDisorderMPS, O::AbstractBondTensor)
    v, n = id(ComplexF64, space(ρ[1, 1], 1)), id(ComplexF64, space(ρ[1, 1], 1))
    for i in 1:length(ρ)
        v = sum(ρ.ps[i][p] * _left_transfer(v, W, O) for (p, W) in enumerate(ρ[i]))
        n = transfer_left(ρ, i)(n)
        m = LinearAlgebra.norm(n)
        v, n = v / m, n / m
    end
    return real(tr(v) / tr(n))
end

# Compute correlation function of two local operators at site i and site j
function correlator(ρ::FiniteDisorderMPS, O1::AbstractBondTensor, O2::AbstractBondTensor, i::Int, j::Int)
    O1s = fill(O1, num_hamiltonian_sectors(ρ))
    O2s = fill(O2, num_hamiltonian_sectors(ρ))

    return correlator(ρ, O1s, O2s, i, j)
end

# Compute correlation function between O1 at site i and O2 at sites k = i+1..j
function correlator(ρ::FiniteDisorderMPS, O1s::Vector{<:AbstractBondTensor}, O2s::Vector{<:AbstractBondTensor}, i::Int, j::Int)
    (1 <= i < j <= length(ρ)) || throw(ArgumentError("Need 1 ≤ i < j ≤ L"))

    Cs = Vector{ComplexF64}(undef, j-i)
    ls, rs = environments(ρ)
    N = tr(rs[1])

    l = ls[i]
    vl = zeros(ComplexF64, space(ρ[i,1],3)', space(ρ[i,1],3)')
    for (p, W) in enumerate(ρ[i])
        @plansor vlO1[-2; -1] := l[2; 1] * W[1 3; -1] * O1s[ρ.sectors[i][p]][4; 3] * conj(W[2 4; -2])
        vl += ρ.ps[i][p]*vlO1
    end
    for k in i+1:j
        Cs[k-i] = _expectation_value(ρ, O2s, k, vl, rs[k+1]) / N
        vl = transfer_left(ρ, k)(vl)
    end
    return real.(Cs)
end
