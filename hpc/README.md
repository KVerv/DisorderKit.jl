# Cluster runs

Two models, both run and compared from the condor dashboard ([condor/README.md](condor/README.md)):
the random golden chain (below) and the [critical random transverse-field Ising chain](#critical-rtfim-with-and-without-z2-symmetry).

## Random golden chain

Ground states of the random golden chain — Fibonacci anyons τ on an open chain of L sites,

    H_w = -Σᵢ J_{wᵢ} P_I(i, i+1),   J_{wᵢ} ∈ {1, a} with probability 1/2 each,

with the hybrid imaginary time evolution of `examples/GoldenChain.jl` (explicit disorder-normalized steps up to τ = 5 at
a small cap, then implicit Crank-Nicolson steps with Δτ = 1 at the final cap), swept over the length L and the coupling
a, to check the scaling of the disorder-averaged middle-bond entanglement entropy S̄(L/2) with L.

| file | what it does |
|---|---|
| `RandomGoldenChain_HybridITE.jl <L> <a>` | one point: the hybrid ITE, stored as `data/RandomGoldenChain_HybridITE/<tag>/L<L>/a<a>.jld2`; `--status` / `--path` for the sweep scripts; unconverged states continue from the stored state when MAXITER is raised |
| `observables_RandomGoldenChain_HybridITE.jl <L> <a> [...]` | S̄(l) = 𝔼_w S_w(l) for every bond (all 2^(L-1) words if ≤ N_SAMPLES, else N_SAMPLES sampled words), E/L and convergence, as `a<a>_obs.csv` next to the state |
| `plot_RandomGoldenChain_HybridITE.jl <tag>` | S̄(L/2) against L (one curve per a, fit S̄ = (c/6) ln(2L/π) + s₀) and the local slope c(L) = 6 ΔS̄/Δln L, as `plots/RandomGoldenChain_HybridITE_<tag>.png` |
| `condor/` | the HTCondor sweep and its dashboard: see [condor/README.md](condor/README.md) |

The tag names the fixed settings, e.g. `L-a_tw5.0_dtw0.05_Dw8_dt1.0_D16` (warm-up τ, Δτ and cap, implicit Δτ and cap),
with `_fc<c>` appended when the implicit steps soft-cap log Z(u) in their inverse-norm filters (FILTER_CAP = c,
c·tanh(log Z/c)). With disorder the spread of log Z over the words grows with L, and without a cap the filter fails its
probe check (`DomainError: inverse-norm filter inadmissible on the probe words`) at larger L.

A single point without condor, from the repo root:

    export TAG=L-a_tw5.0_dtw0.05_Dw8_dt1.0_D16_fc1.0 DATA_DIR=data TAU_WARM=5.0 DTAU_WARM=0.05 D_WARM=8 DTAU=1.0 MAXD=16 FILTER_CAP=1.0 \
           MAXITER=30 CONVTOL=1e-7 N_SAMPLES=1000
    julia --project=. hpc/RandomGoldenChain_HybridITE.jl 24 0.5000
    julia --project=. hpc/observables_RandomGoldenChain_HybridITE.jl 24 0.5000
    julia --project=examples hpc/plot_RandomGoldenChain_HybridITE.jl $TAG

## Critical RTFIM, with and without Z2 symmetry

H_w = -Σᵢ J_{wᵢ} ZᵢZᵢ₊₁ - Σᵢ h_{wᵢ} Xᵢ on an open chain, h and J ∈ {1, e^(-2W)} with probability 1/2 each: critical for every W.
The same hybrid ITE from |+…+⟩, swept over L and W, with ordinary tensors (`SYMMETRY=none`) or tensors that conserve the parity
∏ X (`SYMMETRY=Z2`), on CPUs (`DEVICE=cpu`) or with the linear solve on a GPU (`DEVICE=gpu`, environment `bench/gpu`).

| file | what it does |
|---|---|
| `RTFIM_HybridITE.jl <L> <W>` | one point, stored as `data/RTFIM_HybridITE/<tag>/L<L>/W<W>.jld2` with the time and memory of every step; stops before `JOB_DEADLINE` and continues from the stored state when it is run again |
| `observables_RTFIM_HybridITE.jl <L> <W> [...]` | `W<W>_obs.csv`: S̄(L/2) and its difference from the exact free-fermion state over the same realizations, energy error, parity, run time, RAM and GPU memory |
| `plot_RTFIM_compare.jl <tag> [...]` | compares sweeps: `plots/RTFIM_HybridITE_compare_entropy.png` and `…_diagnostics.png` |

The tag starts with symmetry and device, e.g. `L-W_Z2_gpu_tw5.0_dtw0.05_Dw8_dt1.0_D32_fc1.0`. 1 - parity measures how much a run
without symmetry broke the Z2 symmetry. A single point without condor:

    export TAG=L-W_Z2_cpu_tw5.0_dtw0.05_Dw8_dt1.0_D32_fc1.0 SYMMETRY=Z2 DEVICE=cpu DATA_DIR=data TAU_WARM=5.0 DTAU_WARM=0.05 \
           D_WARM=8 DTAU=1.0 MAXD=32 FILTER_CAP=1.0 MAXITER=30 CONVTOL=1e-7 N_SAMPLES=1000
    julia --project=. hpc/RTFIM_HybridITE.jl 16 0.8000
    julia --project=. hpc/observables_RTFIM_HybridITE.jl 16 0.8000
    julia --project=examples hpc/plot_RTFIM_compare.jl $TAG
