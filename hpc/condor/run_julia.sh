#!/bin/bash
#
# Executable of the HTCondor jobs of hpc/condor/*.sh: runs Julia scripts of this repo in the job sandbox, which holds
# the transferred Project.toml, Manifest.toml, src/ and the scripts (at their relative paths, preserve_relative_paths).
#   run_julia.sh <script.jl> <args...> [:: <script2.jl> <args...> ...]
# Several scripts separated by `::` run one after the other in the same Julia setup; the job stops at the first failure.
# Environment (set by the submit file): HOME (/tmp/<login>), JULIA_THREADS (default 1), REMOVE_STATES (see below),
# RUN_PROJECT (the Julia environment, default . = the slim root environment of the jobs; the plot job uses examples,
# which has CairoMakie), and the scripts' own variables.
#
# Julia: the version the Manifest was resolved with (julia_version in Manifest.toml; override with JULIA_VERSION), run
# through juliaup. The first job on a machine installs juliaup and that version in $HOME/.juliaup; later jobs reuse it
# (and the package depot $HOME/.julia). On the UGent pool /tmp is private to every job (MOUNT_UNDER_SCRATCH), so every
# job installs from scratch (about 8 minutes); on a pool with a shared /tmp, jobs on the same machine set up one at a time
# (flock on $HOME/.juliaup.lock). Pkg.instantiate() sometimes hangs forever without output (a stalled download; Pkg has
# no timeout, and a blocked Julia can ignore SIGTERM), so every attempt is limited to SETUP_TIMEOUT seconds (default 1800,
# then SIGKILL after 60 s more) and retried up to SETUP_ATTEMPTS
# times (default 3); then the job fails with a clear message. Only Pkg.instantiate() is run, no Pkg.precompile(): the
# script's `using` precompiles just the packages it needs.
# TIME_LIMIT (s, optional) limits the whole job, counted from its start (with the setup). The scripts get the time it ends as
# JOB_DEADLINE (unix time) and are expected to stop by themselves; a script that does not is killed: the last one 60 s before
# the deadline, the ones before it TIME_RESERVE s (default 900) before the deadline, to leave time for the last. A killed
# script does not stop the job: the next one works with what it left behind.
# Progress markers on stdout (read by the dashboard through condor_tail): "== HH:MM:SS setup: <phase>" and
# "== HH:MM:SS julia <script> <args>" before every script.

set -euo pipefail

# REMOVE_STATES=1 (observables jobs of hpc/condor/obs_RGC.sh, which transfer back their whole data folder): on any
# exit, delete the transferred states (*.jld2 under $DATA_DIR) in the sandbox, so only the results go back and the
# states on the access point are never overwritten. Only inside a condor sandbox (_CONDOR_SCRATCH_DIR).
if [ "${REMOVE_STATES:-0}" = "1" ] && [ -n "${_CONDOR_SCRATCH_DIR:-}" ] && [ "$(pwd -P)" = "$(cd "$_CONDOR_SCRATCH_DIR" && pwd -P)" ]; then
    trap 'find "./${DATA_DIR:?}" -name "*.jld2" -type f -delete 2> /dev/null || true' EXIT
fi

if [ -n "${TIME_LIMIT:-}" ]; then
    export JOB_DEADLINE=$(($(date +%s) + TIME_LIMIT))
    export TIME_RESERVE="${TIME_RESERVE:-900}"
fi

echo "Host: $(hostname), started at $(date)${TIME_LIMIT:+, time limit $TIME_LIMIT s}"
echo "Sandbox: $(pwd)"
echo "Arguments: $*"

# Pkg precompiles in parallel with one Julia process per task, by default as many tasks as the machine has cores (not
# the job's request_cpus); each needs up to ~1 GB, which exceeds request_memory on large machines (seen: 7.3 GB peak
# during Pkg.instantiate with 5 GB requested). Limit it (override with JULIA_NUM_PRECOMPILE_TASKS).
export JULIA_NUM_PRECOMPILE_TASKS="${JULIA_NUM_PRECOMPILE_TASKS:-2}"

manifest=$(sed -n 's/^julia_version = "\(.*\)"/\1/p' Manifest.toml)
version="${JULIA_VERSION:-$manifest}"
juliaup="$HOME/.juliaup/bin/juliaup"
JULIA=("$HOME/.juliaup/bin/julia" "+$version")
mkdir -p "$HOME"
echo "== $(date +%T) setup: waiting for the setup lock"
(
    flock 9
    echo "== $(date +%T) setup: julia install"
    if [ ! -x "$juliaup" ]; then
        echo "Installing juliaup in $HOME/.juliaup"
        curl -fsSL https://install.julialang.org | sh -s -- --yes --add-to-path=no --default-channel "$version"
    fi
    if ! "$juliaup" status | grep -q " $version "; then
        echo "Installing Julia $version"
        "$juliaup" add "$version"
    fi
    echo "Julia $("${JULIA[@]}" --startup-file=no -e 'print(VERSION)') (juliaup), HOME = $HOME"
    attempts="${SETUP_ATTEMPTS:-3}"
    for ((i = 1; i <= attempts; i++)); do
        echo "== $(date +%T) setup: Pkg.instantiate (attempt $i of $attempts)"
        rc=0
        timeout --kill-after=60 "${SETUP_TIMEOUT:-1800}" "${JULIA[@]}" --project="${RUN_PROJECT:-.}" --startup-file=no -e 'using Pkg; Pkg.instantiate()' || rc=$?
        [ "$rc" = "124" ] || [ "$rc" = "137" ] || exit "$rc"   # 124: timed out (SIGTERM), 137: SIGKILL after the grace time
        echo "Pkg.instantiate() did not finish within ${SETUP_TIMEOUT:-1800} s on $(hostname) (attempt $i of $attempts)" | tee /dev/stderr
    done
    echo "Pkg.instantiate() hung $attempts times: giving up" | tee /dev/stderr
    exit 1
) 9> "$HOME/.juliaup.lock"
# run_script <1 if it is the last script> <script and arguments>: run it, killed at its time limit if the job has one
run_script() {
    local last="$1" limit rc=0
    shift
    local julia=("${JULIA[@]}" --project="${RUN_PROJECT:-.}" --startup-file=no --threads="${JULIA_THREADS:-1}" "$@")
    if [ -z "${JOB_DEADLINE:-}" ]; then
        "${julia[@]}"
        return
    fi
    limit=$((JOB_DEADLINE - $(date +%s) - 60))
    [ "$last" = "1" ] || limit=$((limit + 60 - TIME_RESERVE))
    [ "$limit" -gt 0 ] || { echo "No time left for: $*" | tee /dev/stderr; return 0; }
    timeout --kill-after=20 "$limit" "${julia[@]}" || rc=$?
    if [ "$rc" = "124" ] || [ "$rc" = "137" ]; then
        echo "Killed at the time limit: $*" | tee /dev/stderr
        return 0
    fi
    return "$rc"
}
nscripts=1
for a in "$@"; do [ "$a" != "::" ] || nscripts=$((nscripts + 1)); done
cmd=()
k=0
for a in "$@" ::; do
    if [ "$a" = "::" ]; then
        k=$((k + 1))
        if [ "${#cmd[@]}" -gt 0 ]; then
            echo "== $(date +%T) julia ${cmd[*]}"
            run_script "$((k == nscripts))" "${cmd[@]}"
        fi
        cmd=()
    else
        cmd+=("$a")
    fi
done
echo "Ended at $(date)"
