#!/bin/bash
#
# HTCondor sweep of the critical random transverse-field Ising chain (hpc/RTFIM_HybridITE.jl) over the length L and the
# disorder strength W: one job per point (L, W), all in one condor cluster. Every job runs the hybrid ITE and then the
# observables of the new state (hpc/observables_RTFIM_HybridITE.jl) and returns both files. Run on the access point from the
# repo root, normally through the dashboard (hpc/condor/dashboard/server.py), which builds TAG:
#   TAG=L-W_Z2_cpu_tw5.0_dtw0.05_Dw8_dt1.0_D32_fc1.0 SYMMETRY=Z2 DEVICE=cpu LS="8 16 32" WS="0.4 0.8" bash hpc/condor/sweep_RTFIM.sh
#   DRYRUN=1 ...                    only print the points and the submit file
#   POINTS="8 0.4000,16 0.4000"     exactly these points ("L W" pairs separated by commas; no status check)
#   MAXITER=60 ...                  continue the unconverged points up to 60 implicit steps in total
#   FORCE=1 ...                     resubmit every point from scratch
#   SEED=12345 ...                  seed of the compressions (default 20266001)
#
# SYMMETRY: none or Z2 (parity-conserving tensors). DEVICE: cpu, or gpu: the linear solve of the implicit steps on one GPU,
# with the Julia environment bench/gpu, on the machines of GPU_REQUIREMENTS (default tensorval).
# TIME_LIMIT (s; empty: none; default 14400 = 4 h for DEVICE = gpu, none for cpu) counts from the start of the job, with the
# Julia setup: the simulation stops in time, TIME_RESERVE s (900) before the end for the observables, and the job returns the
# unfinished state. Submitting the sweep again continues it. condor holds a job that is still running at the limit.
#
# L is an integer, W is formatted %.4f in the file names. TAG names the sweep: the dashboard builds it from SYMMETRY, DEVICE
# and the fixed parameters TAU_WARM, DTAU_WARM, D_WARM, DTAU, MAXD and FILTER_CAP (empty: no soft cap of log Z).
#
# Files (no shared filesystem: the job's files are transferred back to the same relative paths, DATA_DIR = data):
#   data/RTFIM_HybridITE/<TAG>/L<L>/W<W>.jld2 and W<W>_obs.csv
#   logs/RTFIM_HybridITE/<TAG>/condor/   logs, points and submit files
# Job attributes: BHC_model = "RTFIM", BHC_stage = "ite", BHC_tag, BHC_x (L), BHC_y (W) (the dashboard matches jobs with them).

set -euo pipefail

[ -f Project.toml ] && [ -d hpc/condor ] || { echo "run from the repo root"; exit 1; }
[ "$#" = "0" ] || { echo "usage: [ENV=...] bash hpc/condor/sweep_RTFIM.sh (no arguments; L is a grid axis, LS)"; exit 1; }

TAG="${TAG:?TAG not set (the dashboard builds it)}"
export TAG

# Fixed parameters
export SYMMETRY="${SYMMETRY:-none}"
export DEVICE="${DEVICE:-cpu}"
case "$SYMMETRY" in none|Z2) ;; *) echo "SYMMETRY = $SYMMETRY should be none or Z2"; exit 1;; esac
case "$DEVICE" in cpu|gpu) ;; *) echo "DEVICE = $DEVICE should be cpu or gpu"; exit 1;; esac
export TAU_WARM="${TAU_WARM:-5.0}"
export DTAU_WARM="${DTAU_WARM:-0.05}"
export D_WARM="${D_WARM:-8}"
export DTAU="${DTAU:-1.0}"
export MAXD="${MAXD:-32}"
export FILTER_CAP="${FILTER_CAP-1.0}"   # set but empty (FILTER_CAP=): no cap
export MAXITER="${MAXITER:-30}"
export CONVTOL="${CONVTOL:-1e-7}"
export SEED="${SEED:-20266001}"
export DATA_DIR=data
[ "${FORCE:-0}" = "1" ] && RESUME=0
export RESUME="${RESUME:-1}"
# Observables computed in the same job
N_SAMPLES="${N_SAMPLES:-1000}"

# Resources per job
PPN="${PPN:-8}"
JULIA_THREADS="${JULIA_THREADS:-1}"
BLAS_THREADS="${BLAS_THREADS:-$PPN}"
OBS_THREADS="${OBS_THREADS:-$PPN}"
REQUIREMENTS="${REQUIREMENTS:-}"
TIME_RESERVE="${TIME_RESERVE:-900}"
if [ "$DEVICE" = "gpu" ]; then
    MEM="${MEM:-32 G}"
    DISK="${DISK:-30 G}"
    TIME_LIMIT="${TIME_LIMIT-14400}"
    GPU_REQUIREMENTS="${GPU_REQUIREMENTS-Machine == \"tensorval.ugent.be\"}"
    REQUIREMENTS="$GPU_REQUIREMENTS${REQUIREMENTS:+${GPU_REQUIREMENTS:+ && }($REQUIREMENTS)}"
    project=bench/gpu
    inputs="Project.toml, Manifest.toml, src, bench/gpu/Project.toml, bench/gpu/Manifest.toml"
else
    MEM="${MEM:-6 G}"
    DISK="${DISK:-2 G}"
    TIME_LIMIT="${TIME_LIMIT-}"
    project=.
    inputs="Project.toml, Manifest.toml, src"
fi
if [ -n "$TIME_LIMIT" ] && [ "$TIME_LIMIT" -le "$TIME_RESERVE" ]; then
    echo "TIME_LIMIT = $TIME_LIMIT s leaves no time for the simulation (TIME_RESERVE = $TIME_RESERVE s)"; exit 1
fi
NICE="${NICE:-TRUE}"
UG_NAME="${UG_NAME:-$USER}"
JULIA="${JULIA:-$HOME/.juliaup/bin/julia +$(sed -n 's/^julia_version = "\(.*\)"/\1/p' Manifest.toml)}"

script=hpc/RTFIM_HybridITE.jl
obsscript=hpc/observables_RTFIM_HybridITE.jl
OBS_VERSION=$(git hash-object "$obsscript" 2> /dev/null || echo "")
folder="$DATA_DIR/RTFIM_HybridITE/$TAG"

# Points of this sweep that still have a job in the queue ("L a" per line)
active=""
if command -v condor_q > /dev/null 2>&1; then
    active=$(condor_q "$USER" -constraint "BHC_model =?= \"RTFIM\" && BHC_stage =?= \"ite\" && BHC_tag =?= \"$TAG\"" \
             -af BHC_x BHC_y 2> /dev/null || true)
fi

point() { LC_ALL=C printf "%d %.4f" "$1" "$2"; }
candidates=()
if [ -n "${POINTS:-}" ]; then
    IFS=',' read -ra pairs <<< "$POINTS"
    for p in "${pairs[@]}"; do
        read -r x y <<< "$p"
        [ -n "${y:-}" ] || continue
        candidates+=("$(point "$x" "$y")")
    done
else
    for x in ${LS:?LS not set}; do
        for y in ${WS:?WS not set}; do
            candidates+=("$(point "$x" "$y")")
        done
    done
fi

points=()
resume=()
rerun=0
skipped=0
queued=0
for p in "${candidates[@]}"; do
    read -r x y <<< "$p"
    if [ -n "$active" ] && grep -qx "$x $y" <<< "$active"; then
        echo "queued L=$x W=$y (job in the queue)"
        queued=$((queued + 1))
        continue
    fi
    if [ -z "${POINTS:-}" ] && [ "${FORCE:-0}" != "1" ]; then
        mapfile -t st < <($JULIA --project=. --startup-file=no $script --status "$x" "$y")
        case "${st[2]}" in
            uptodate) echo "skip   L=$x W=$y (${st[3]})"; skipped=$((skipped + 1)); continue;;
            rerun)    echo "rerun  L=$x W=$y (${st[3]})"; rerun=$((rerun + 1));;
            resume)   echo "resume L=$x W=$y (${st[3]})"; resume+=("$x $y"); continue;;
        esac
    elif [ "$RESUME" = "1" ] && [ -f "$folder/L$x/W$y.jld2" ]; then
        resume+=("$x $y")   # POINTS: the job decides whether the state can be continued
        continue
    fi
    points+=("$x $y")
done
total=$((${#points[@]} + ${#resume[@]}))
counts="${#points[@]} from scratch ($rerun rerun), ${#resume[@]} resumed"
if [ "$total" = "0" ]; then
    echo "nothing to submit, $skipped skipped (done), $queued already queued"
    exit 0
fi

logdir="logs/RTFIM_HybridITE/$TAG/condor"
stamp=$(date +%Y%m%d_%H%M%S)
pointsfile="$logdir/points_$stamp.txt"
resumefile="$logdir/resume_$stamp.txt"
submitfile="$logdir/sweep_$stamp.submit"
reqs="has_julia${REQUIREMENTS:+ && ($REQUIREMENTS)}"
pointfile="$folder/L\$(x)/W\$(y)"

submit=$(cat <<EOF
# RTFIM hybrid ITE + observables, tag $TAG (generated by hpc/condor/sweep_RTFIM.sh)
JOBNAME = RTFIM
UG_NAME = $UG_NAME

executable          = hpc/condor/run_julia.sh
transfer_executable = TRUE
arguments           = "$script \$(x) \$(y) :: --threads=$OBS_THREADS $obsscript \$(x) \$(y)"
environment         = "HOME=/tmp/\$(UG_NAME) RUN_PROJECT=$project TIME_LIMIT=$TIME_LIMIT TIME_RESERVE=$TIME_RESERVE JULIA_THREADS=$JULIA_THREADS BLAS_THREADS=$BLAS_THREADS TAG=$TAG SYMMETRY=$SYMMETRY DEVICE=$DEVICE TAU_WARM=$TAU_WARM DTAU_WARM=$DTAU_WARM D_WARM=$D_WARM DTAU=$DTAU MAXD=$MAXD FILTER_CAP=$FILTER_CAP MAXITER=$MAXITER CONVTOL=$CONVTOL SEED=$SEED RESUME=$RESUME DATA_DIR=$DATA_DIR N_SAMPLES=$N_SAMPLES OBS_VERSION=$OBS_VERSION"

should_transfer_files   = TRUE
preserve_relative_paths = TRUE
when_to_transfer_output = ON_EXIT
transfer_input_files    = $inputs, $script, $obsscript
transfer_output_files   = $pointfile.jld2, ${pointfile}_obs.csv

nice_user      = $NICE
request_cpus   = $PPN
request_memory = $MEM
request_disk   = $DISK
requirements   = $reqs
rank           = cpu_performance
$([ "$DEVICE" = "cpu" ] || echo "request_gpus   = 1")
$([ -z "$TIME_LIMIT" ] || printf '%s\n' "# Backstop: the job ends itself before the limit" "allowed_execute_duration = $TIME_LIMIT")

# Labels for matching jobs to sweep points (hpc/condor/*.sh, dashboard)
+BHC_model = "RTFIM"
+BHC_stage = "ite"
+BHC_tag   = "$TAG"
+BHC_x     = "\$(x)"
+BHC_y     = "\$(y)"

output = $logdir/\$(JOBNAME)_L\$(x)_W\$(y)_\$(Cluster).out
error  = $logdir/\$(JOBNAME)_L\$(x)_W\$(y)_\$(Cluster).err
log    = $logdir/\$(Cluster).log

$([ "${#points[@]}" = "0" ] || echo "queue x, y from $pointsfile")
$([ "${#resume[@]}" = "0" ] || printf '%s\n' "" "# Resumed points: their stored state is transferred to the job, which continues the implicit steps from it" \
    "transfer_input_files    = $inputs, $script, $obsscript, $pointfile.jld2" \
    "queue x, y from $resumefile")
EOF
)

if [ "${DRYRUN:-0}" = "1" ]; then
    [ "${#points[@]}" = "0" ] || printf '%s\n' "${points[@]}" | sed 's/^/point  /'
    [ "${#resume[@]}" = "0" ] || printf '%s\n' "${resume[@]}" | sed 's/^/resume /'
    echo "$submit" | sed 's/^/       | /'
    echo "$total job(s) to submit ($counts), $skipped skipped (done), $queued already queued"
else
    mkdir -p "$logdir"
    [ "${#points[@]}" = "0" ] || printf '%s\n' "${points[@]}" > "$pointsfile"
    [ "${#resume[@]}" = "0" ] || printf '%s\n' "${resume[@]}" > "$resumefile"
    echo "$submit" > "$submitfile"
    condor_submit "$submitfile"
    echo "$total job(s) submitted ($counts), $skipped skipped (done), $queued already queued; submit file $submitfile"
fi
