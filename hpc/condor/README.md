# Random golden chain and RTFIM sweeps on an HTCondor pool

Sweeps of the random golden chain (`hpc/RandomGoldenChain_HybridITE.jl`, see [../README.md](../README.md)) over the
length L and the coupling a of J ∈ {1, a}, and of the critical RTFIM over L and the disorder strength W
([below](#rtfim-symmetry-gpu-jobs-and-comparisons)), plus a dashboard on the laptop that drives them.

| file | what it does |
|---|---|
| `dashboard/server.py`, `dashboard/index.html` | the dashboard (below): grid of the sweep, submit, gather, plot |
| `sweep_RGC.sh` | one job per point (L, a): the hybrid ITE and then the observables of the new state; both files come back |
| `obs_RGC.sh` | observables-only jobs, to recompute observables (e.g. more sampled words) without rerunning the ITE |
| `sweep_RTFIM.sh`, `obs_RTFIM.sh` | the same for the RTFIM (`hpc/RTFIM_HybridITE.jl`), on CPUs or on a GPU |
| `run_julia.sh` | the job executable: installs Julia (juliaup) and the packages (`Pkg.instantiate()`, with a timeout and retries), runs the scripts |
| `sweep_status.jl` | the state of every point of a sweep as JSON (used by the dashboard) |
| `condor.local.env.example` | template for the connection settings (the real `condor.local.env` is gitignored) |

A sweep is a **tag**, which names the fixed settings of the hybrid ITE, e.g. `L-a_tw5.0_dtw0.05_Dw8_dt1.0_D16`
(warm-up: τ = 5, Δτ = 0.05, cap 8; implicit: Δτ = 1, cap 16; built by the dashboard and passed to the scripts as
`TAG`), with `_fc<c>` appended when FILTER_CAP = c soft-caps log Z(u) in the implicit steps' filters (needed with
disorder at larger L). Its grid has L (an integer) as columns and a (`%.4f` in the file names) as rows:

    data/RandomGoldenChain_HybridITE/<tag>/L<L>/a<a>.jld2       (state, per-step diagnostics, parameters)
    data/RandomGoldenChain_HybridITE/<tag>/L<L>/a<a>_obs.csv    (S̄(L/2) ± error, S̄(l) profile, E/L, ϵ_conv)

## Dashboard (recommended)

On the laptop, from the repo root (on the university network or VPN):

    python3 hpc/condor/dashboard/server.py

The first start asks for the access point's host name, ssh port, your login and the repo folder there, and saves them
in `hpc/condor/condor.local.env`. That file is gitignored: connection details never end up in the (public) repo.
Then it asks for your password once (the ssh connection is kept open for 12 h) and opens `http://localhost:8765`.
Nothing to install (Python standard library); the one-time setup on the access point below is still needed.

The page shows:

- a **grid** of the sweep (columns L, rows a), one square per point, coloured by its job state or (*Colour by*) by
  S̄(L/2), E/L, ϵ_conv or the number of implicit steps, with a colour bar. Job states: ✓ done (converged),
  ~ unconverged, ▶ running, … queued, ! held, ✕ failed (job ended without a result), grey not submitted. A dot in the
  corner shows the observables (amber: outdated), a bar at the bottom that the result is still on the access point.
  Hover for ϵ_conv, steps, machine and run time; click for details and the job's log (live output for a running job).
  A running point shows its CPU use and current step (setup phase, or warm-up / implicit iteration with the time it
  entered it); an amber corner marks a running job that used almost no CPU for more than 30 minutes (stuck);
- **Running jobs**: *Check running jobs* reads the live output of all running jobs (condor_tail) and lists their
  runtime, CPU use, stage, iteration and how long they are in it, longest first;
- counts, a progress bar, what is on the laptop and what still waits on the access point; it refreshes every 20 s;
- the **entanglement-scaling plot** once it is made;
- a theme switch (Auto / Light / Dark).

The workflow, one button each:

1. **Submit**: pulls the latest code on the access point (warns if the laptop has uncommitted or unpushed changes, since
   the cluster runs the code on GitHub) and submits every grid point without a result on the laptop or the access point.
   Each job runs the hybrid ITE and the observables. Points that are done or in the queue are skipped; raise MAXITER
   to continue unconverged points from their stored state with more implicit steps (up to MAXITER in total; a state
   that is only on the laptop is uploaded first). A point whose run stopped early (an implicit step failed: its filter
   stayed inadmissible after the retries; the stored state is the last completed step, "Why" says which step) is
   continued by Submit without raising MAXITER, or lower CONVTOL to rerun them from scratch. FORCE restarts every
   point from scratch. *Preview* shows what would be submitted.
2. **Gather**: copies the finished results to this repo's `data/` (rsync), then deletes them on the access point, with
   their logs, and the cluster logs and submit files once no job of the sweep is left. A file is deleted only after it was
   copied completely, and results younger than 2 minutes or of points still in the queue wait for the next Gather. The
   laptop is the archive; nothing piles up on the access point. Logs of held or failed points are kept until resolved.
3. **Plot**: runs `hpc/plot_RandomGoldenChain_HybridITE.jl` on the laptop's data and shows the figure: S̄(L/2) against
   L (one colour per a, with the fit S̄ = (c/6) ln(2L/π) + s₀) and the local slope c(L) = 6 ΔS̄/Δln L between
   consecutive L, with c = 7/10 of the clean chain for reference; `plots/RandomGoldenChain_HybridITE_<tag>.png`.
   LMIN drops the smaller L from the fits.

- **Recompute observables**: for points whose observables are missing or outdated: a larger N_SAMPLES, or a changed
  observables script (every observables file stores the `git hash-object` of the script that made it, so after you change
  `hpc/observables_RandomGoldenChain_HybridITE.jl` and push, all points show as outdated). Uploads only the needed states
  to the access point and runs observables-only jobs; the ITE is not rerun. Gather afterwards. Each job computes
  "Points per obs job" points (`CHUNK`, default 20) in one Julia process, so the ~10 min setup is paid once per chunk.
  A failing point does not stop the others in its job (the job then ends with exit code 1).
- **Recompute point**: one point from scratch with a new random seed (also a converged one).
- **Remove held** (then Submit resubmits them) and **Remove all jobs** of the sweep.

The parameters (grid, model, convergence, observables, plot, resources) are in the form and remembered per sweep. The
model parameters set the run tag, so changing them switches to another sweep. Sweeps on the laptop, on the access point
or in the queue are in the selector at the top; `http://localhost:8765/?tag=<run tag>` opens one directly. Closing the
dashboard does not affect the jobs. `--help` lists the options; `--selftest` checks the server logic offline.

## RTFIM: symmetry, GPU jobs and comparisons

The model selector at the top switches between the golden chain and the critical RTFIM (grid: L and W, h, J ∈ {1, e^(-2W)}).
*Symmetry* (none or Z2) and *Run on* (CPU or GPU) are part of the tag, so each combination is a sweep of its own. To compare them,
submit the same grid once per combination.

- **GPU jobs** run on tensorval (*GPU machines*) with the environment `bench/gpu`. Only the linear solve of the implicit steps runs on
  the GPU, so a gain is expected only at large bond dimension (measurements: `docs/gpu-plan.md`, golden chain).
- **Time limit** (at most 4 h, with the ~10 min setup): the simulation stops before the limit, leaves 15 min for the observables, and
  the job returns its unfinished state. The point is then *unconverged* with the reason "time limit reached", and **Submit continues
  it** from that state, also after a Gather. The random numbers of a step depend only on its number, so a resumed run does the same
  steps as an uninterrupted one. If a step hangs, the script is killed and the last state it stored (every 5 min) is returned. As a
  backstop condor holds a job that is still running at the limit (`allowed_execute_duration`).
- If the observables do not fit in the time left, the point shows them as outdated: press *Recompute observables* (CPU jobs).
- A job that condor evicts (`nice_user`) starts again from the state it was submitted with. Untick nice_user for long GPU runs.
- **Compare sweeps**: tick sweeps (the first one is the reference) for a table of entropy, error, parity, run time, time per step, RAM,
  GPU memory and bond dimension. *Make plots* draws the middle-cut entropy against L, its difference from the exact free-fermion
  result and the local slope, and the cost against L. Run time is without Julia's compilation, which has its own column. Times on
  different machines (marked *) are not directly comparable: fix the machine with *Extra requirements* for a timing comparison.

Without the dashboard:

    TAG=L-W_Z2_gpu_tw5.0_dtw0.05_Dw8_dt1.0_D32_fc1.0 SYMMETRY=Z2 DEVICE=gpu LS="16 32" WS="0.4 0.8" DRYRUN=1 bash hpc/condor/sweep_RTFIM.sh

with `TIME_LIMIT` (s, 14400 for GPU jobs, none for CPU jobs), `TIME_RESERVE` (s for the observables, 900) and `GPU_REQUIREMENTS`.

## How it works

The pool has no shared filesystem. Every job gets `Project.toml`, `Manifest.toml`, `src/` and its Julia scripts, runs in
a sandbox on the execute node and only its result files are transferred back. Julia is the version the Manifest was
resolved with, through juliaup, installed in `/tmp/<login>/.juliaup` with the package depot `/tmp/<login>/.julia`
(`HOME=/tmp/<login>`). On this pool `/tmp` is private to every job (`MOUNT_UNDER_SCRATCH`), so every job installs Julia
and the packages from scratch (about 8 minutes). `Pkg.instantiate()` sometimes hangs without output (a stalled
download), so `run_julia.sh` limits every attempt to `SETUP_TIMEOUT` seconds (1800) and retries it up to
`SETUP_ATTEMPTS` times (3) before the job fails. `DATA_DIR` is always the relative path `data`, so with
`preserve_relative_paths` a result lands at the same path in the repo on the access point.

Each script writes its points file and submit file to `logs/RandomGoldenChain_HybridITE/<tag>/condor/`
(`…/condor/obs/` for observables-only jobs), next to the job `.out`/`.err` and the cluster `.log`. The jobs carry the
attributes `BHC_model = "RGC"`, `BHC_stage` (`ite` or `obs`), `BHC_tag`, `BHC_x` (L) and `BHC_y` (a)
(observables-only jobs, which hold several points: `BHC_points = "L1_a1,L2_a2,..."` instead), so a point is never
submitted twice while it is queued. Observables-only jobs have one `.out`/`.err` per job (`RGC_obs_<cluster>.<proc>`),
with a line `== HH:MM:SS point k of n: L = …, a = …` before each point; they transfer back the sweep folder, from which
`run_julia.sh` first deletes the copies of the states (`REMOVE_STATES=1`), so only the `_obs.csv` files return.

## One-time setup on the access point

    ssh -p <port> <login>@<access point>
    curl -fsSL https://install.julialang.org | sh -s -- --yes   # juliaup in ~/.juliaup
    source ~/.bashrc
    juliaup add 1.12.6                                          # the Manifest's julia_version
    git clone https://github.com/KVerv/DisorderKit.jl.git && cd DisorderKit.jl
    julia +1.12.6 --project=. -e 'using Pkg; Pkg.instantiate()'

The jobs use the root environment, which holds only what `src/` and the job scripts load; the plotting packages are in
`examples/` (see the top-level README), so a job's setup does not precompile them. The plot runs on the laptop.

The scripts call `~/.juliaup/bin/julia +<Manifest version>` on the access point (override with `JULIA=...`). To see
the pool: `condor_status -constraint has_julia -af:h machine cpus memory cpu_performance | sort -u`.

## Without the dashboard (on the access point, from the repo root)

    git pull
    export TAG=L-a_tw5.0_dtw0.05_Dw8_dt1.0_D16_fc1.0 TAU_WARM=5.0 DTAU_WARM=0.05 D_WARM=8 DTAU=1.0 MAXD=16 FILTER_CAP=1.0
    LS="12 24 48" AS="0.25 0.5 1" DRYRUN=1 bash hpc/condor/sweep_RGC.sh    # the points and the submit file
    LS="12 24 48" AS="0.25 0.5 1" bash hpc/condor/sweep_RGC.sh
    LS="12 24 48" AS="0.25 0.5 1" MAXITER=60 bash hpc/condor/sweep_RGC.sh  # continue unconverged points

Without `POINTS` the sweep script decides from the states on the access point only, so after a Gather (states only on the
laptop) it would submit those points again: use the dashboard, or pass `POINTS="L a,L a,…"` explicitly.

Parameters (environment): `TAG`, `LS`, `AS`, `POINTS`, `TAU_WARM`, `DTAU_WARM`, `D_WARM`, `DTAU`, `MAXD`, `FILTER_CAP`, `MAXITER`
(implicit steps), `CONVTOL`, `SEED`, `RESUME` (default 1; 0: no resume), `N_SAMPLES` (observables), `FORCE`, `DRYRUN`.
Condor resources: `PPN` (request_cpus; 8 sweep, 4 observables-only), `JULIA_THREADS`, `BLAS_THREADS` (ITE: 1 and
`PPN`), `OBS_THREADS` (observables in the sweep job: `PPN`), `CHUNK` (points per observables-only job, 20), `MEM`
("6 G"), `DISK` ("2 G", per job), `REQUIREMENTS` (extra requirements, e.g. `"cpu_performance > 7"`), `NICE`
(`nice_user`, TRUE: only idle slots), `UG_NAME` (default `$USER`). There is no walltime on condor; `TIME_LIMIT` (RTFIM jobs) is enforced by `run_julia.sh`.

## Monitoring and troubleshooting

    condor_q -nobatch                         # status of every job (I idle, R running, H held)
    condor_q -run                             # which machine runs which job
    condor_tail -follow -stderr 123.4         # live output of a running job
    condor_q -hold -af:jh HoldReason          # why jobs are held
    condor_q -better-analyze 123.4            # why a job does not start
    condor_rm 123                             # remove a cluster (or 123.4, or -all)

A job that crashes does not produce its result files, and condor then puts it on hold ("failed to transfer output").
Read its log (click the point in the dashboard), fix the cause, remove the held jobs and submit again. The first job on
a machine installs juliaup, Julia and the packages in `/tmp/<login>` and is therefore slower; jobs on the same machine
at the same time wait for each other (a lock for the Julia install, Julia's own locks for precompilation).
