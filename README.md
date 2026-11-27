# DisorderKit.jl
Julia code for studying random quantum systems with tensor networks

## Environments

- `Project.toml` (repo root): the package itself, only what `src/` and the cluster job scripts in `hpc/` load. The
  cluster jobs install and precompile this one, so keep it slim (no plotting or development packages).
- `examples/Project.toml`: DisorderKit (from `src/`) plus CairoMakie, LsqFit, Revise, Distributions, Symbolics, …
  Use it for `examples/`, `plot_make/`, `test/`, the plot scripts in `hpc/` and the REPL / VS Code
  (Julia: Activate This Environment on `examples/`):

      julia --project=examples -e 'using Pkg; Pkg.instantiate()'   # once, and after a pull that changes it
      julia --project=examples examples/FiniteBoseHubbard.jl

  To add a package for scripts: `julia --project=examples -e 'using Pkg; Pkg.add("X")'`; only add it to the root
  `Project.toml` if `src/` needs it.

## Algorithms

A disordered chain is a `FiniteDisorderMPS`: one MPS per disorder realization w (word), sharing the tensors per site and
disorder sector. Nothing is exported; call everything as `DisorderKit.f`. Both ground-state algorithms run through

    ψ, data, info = DisorderKit.groundstate(ψ0, Hs, dτ, alg)

with `Hs` a disorder Hamiltonian (`random_transverse_field_ising`, `random_bose_hubbard`, `disorder_hamiltonian`,
`golden_chain`, …), and keep every conditional state normalized. All contractions are planar, so both work for
Trivial, U₁, SU₂ and anyonic (Fibonacci) symmetries.

- `Groundstate_FiniteNormalizedITE` (`src/FiniteNormalizedITE.jl`): explicit steps with a Taylor time-evolution MPO.
  Per step a normalization filter f(w) ≈ Z(w)^(-1/2) is fitted by a nested cross (`normalization = :direct` queries
  Z(w) per word, `:partition` compresses √P Z first), then f ⊙ (U ψ) is compressed with successive randomized
  compression (`src/FiniteSRC.jl`; incremental QR, prefix leave-one-out estimates, sparse prefix checkpoints) and
  rounded to the cap. Stage sizes are relative to the cap `maxD` (cross width, filter rank, sketch width).
- `Groundstate_FiniteImplicitITE` (`src/FiniteImplicitITE.jl`, `src/ImplicitEnergy.jl`): implicit θ-scheme steps
  (I + θ dτ G) x = (I - (1-θ) dτ G) y with G(u) = H(u) - E(u), stable for dτ ~ 1. E(u) is a one-site shift plus a
  compressed residual energy (`normalized_shift_and_energy`); the linear system is solved for all words at once by
  two-site sweeps (KrylovKit), and the conditional norms are reset variationally when they drift. It needs a reasonably
  normalized start: run a short `Groundstate_FiniteNormalizedITE` warm-up at a small cap first
  (`examples/RTFIM_implicit.jl`).

Observables of the result: `energy_density`, `expectation_value`, `correlator` (exact disorder averages),
`conditional_*` per word and `disorder_average` (enumerated or sampled). `sample_RTFIM` is the exact free-fermion
reference of the random transverse-field Ising chain.

Checkpoints: `save_state(file, ψ; meta...)` and `load_state(file) -> (ψ, meta)` store a state in a JLD2 file that does
not depend on TensorKit's internal types; both algorithms write one with `checkpoint_file` (every `checkpoint_every`
steps and at the end), and a run resumes by passing the loaded state as `ψ0`.

## Tests

    julia --project -t 4 -e 'using Pkg; Pkg.test(; julia_args = ["-O1"])'

The suite itself runs in under a minute; almost all of its time is compiling the contraction kernels for every
symmetry, which `-O1` roughly halves.
