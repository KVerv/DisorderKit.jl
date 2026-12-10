# DisorderKit: ground states of disordered chains as a FiniteDisorderMPS (one MPS per disorder realization, sharing
# tensors per site and disorder sector), found with disorder-normalized imaginary time evolution
# (Groundstate_FiniteNormalizedITE, explicit steps) or implicit θ-scheme steps (Groundstate_FiniteImplicitITE), and their
# exact or sampled disorder-averaged observables
module DisorderKit
__precompile__(true)

using TensorKit, MPSKit, BlockTensorKit, MatrixAlgebraKit
using LinearAlgebra, StatsBase, Random
using Crayons, TimerOutputs, ProgressBars
using BenchmarkFreeFermions
import KrylovKit, JLD2, Adapt

const AbstractMPSTensor = AbstractTensorMap{T, S, 2, 1} where {T, S}
const AbstractMPOTensor = AbstractTensorMap{T, S, 2, 2} where {T, S}
const AbstractBondTensor = AbstractTensorMap{T, S, 1, 1} where {T, S}

include("utils.jl")                    # AbstractAlgorithm, Finalizer, robust SVD, space and storage (CPU/GPU) helpers
include("DisorderMPOHam.jl")           # disorder Hamiltonians (generic two-site, RTFIM, Heisenberg, Bose-Hubbard, golden chain) and their time evolution MPO
include("FiniteDisorderMPS.jl")        # the state, environments, energy and exact disorder averages
include("FiniteDisorderMPO.jl")        # finite time evolution MPO
include("FiniteHamiltonianMPO.jl")     # finite Hamiltonian-type MPOs (H, shifted H, I + c H), MPO energies per word
include("ConditionalObservables.jl")   # per-realization observables and their (enumerated or sampled) disorder average
include("Checkpoints.jl")              # JLD2 checkpoints of a FiniteDisorderMPS (save_state, load_state)
include("FiniteDisorderFilter.jl")     # normalization filter (nested cross), Z(u)^power for any power, scalar trains
include("FiniteSRC.jl")                # successive randomized compression: states, partitions, energies, scalar products
include("FiniteSRCGraded.jl")          # its graded variant (any sector type: U₁, SU₂, anyons)
include("FiniteNormalizedITE.jl")      # explicit ground-state algorithm (Groundstate_FiniteNormalizedITE)
include("ImplicitEnergy.jl")           # implicit ITE: one-site energy shift, inverse-norm filter, residual energy
include("FiniteImplicitITE.jl")        # implicit ITE: two-site linear solve, norm reset, Groundstate_FiniteImplicitITE
include("FreeFermionEd.jl")            # exact free-fermion reference of the RTFIM

end # module DisorderKit
