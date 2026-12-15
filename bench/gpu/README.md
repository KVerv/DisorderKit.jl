# GPU benchmark (Phase 0 of `docs/gpu-plan.md`)

Measures whether a GPU speeds up the hot path of the implicit ITE before any of DisorderKit is ported.

| File | What it does |
| --- | --- |
| `extract_local_problem.jl` | From a stored state, rebuilds the two-site operator of the implicit linear solve at the middle bond, times it on the CPU and saves it to `data/*.jld2`. Runs with the root project. |
| `gpu_benchmark.jl` | Times that operator and a full `local_solve` on CPU and GPU (and checks they agree), plus a scaling series over the bond dimension D for trivial and Fibonacci bonds: the MPO term of the operator and the truncated SVD of the split. `--cpu-only` runs without CUDA. |
| `solver_spike.jl` | Krylov vector operations, solver variants and a CUDA profile of the local solve (the Phase 0 follow-up). |
| `linear_step_check.jl` | `implicit_linear_step` on a stored state, CPU against GPU (and SVD placements), repeated in turns: times per section and agreement of energy and log Z(u). `--reps n`, `--cap n`. |
| `split_profile.jl` | The split of the linear step (fuse, SVD, split) piece by piece on CPU and GPU, the cuSOLVER SVD algorithms, and a CUDA profile. |
| `groundstate_check.jl` | Full implicit ITE steps (`groundstate`), CPU against `linear_device = CuArray`: times per section, GC time, and the per-step diagnostics of both. `--steps n`, `--cap n`. |
| `gc_profile.jl` | Where the dead GPU arrays of a linear step come from: per piece (environments, operator applications, one local solve, a bond solve, a split, the whole step), with the contraction allocators off and on, the GPU arrays allocated and freed, and the arrays and time of a full collection after it. `--cap n`. |
| `tensorval.submit` | HTCondor job for tensorval (2× H100 NVL) in the UGent condor pool, through `hpc/condor/run_julia.sh` with `RUN_PROJECT=bench/gpu`. |
| `job_ugent.sh` | PBS job for joltik (V100) or accelgor (A100) on the HPC-UGent Tier-2 clusters. |
| `Project.toml`, `Manifest.toml` | The GPU environment: DisorderKit from `../..`, CUDA, cuTENSOR, Adapt, on the TensorKit 0.17 stack. |

The environment cannot use the root Manifest's TensorKit 0.16.3: its CUDA extension needs cuTENSOR 2, while
TensorOperations ≥ 5.6 needs cuTENSOR 6.

```bash
# CPU (here):
julia --project=. bench/gpu/extract_local_problem.jl data/RandomGoldenChain_HybridITE/<tag>/L48/a1.0000.jld2 bench/gpu/data/local_golden_L48_D64.jld2
# condor (tensorval): copy the job's files to a folder on the access point, keeping their relative paths, and submit
rsync -aR -e "ssh -p <port>" Project.toml Manifest.toml src hpc/condor/run_julia.sh bench/gpu/{Project.toml,Manifest.toml,gpu_benchmark.jl,tensorval.submit} \
    bench/gpu/data/local_golden_L48_D64.jld2 <login>@<access point>:dk_gpu_phase0/
ssh -p <port> <login>@<access point> 'cd dk_gpu_phase0 && condor_submit bench/gpu/tensorval.submit'   # result: bench_gpu_<cluster>.out
# or HPC-UGent Tier-2:
module swap cluster/joltik && qsub bench/gpu/job_ugent.sh
```
