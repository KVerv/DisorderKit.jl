#!/bin/bash
# Phase 0 GPU benchmark (docs/gpu-plan.md) on an HPC-UGent GPU cluster. From the repo root on a login node:
#   module swap cluster/joltik      # V100; or cluster/accelgor (A100)
#   qsub bench/gpu/job_ugent.sh
# Needs Julia 1.12 through juliaup in ~/.juliaup (see hpc/condor/README.md) and the local problem file
# bench/gpu/data/local_golden_L48_D64.jld2 (made by bench/gpu/extract_local_problem.jl; copy it over, it is ~0.7 MB).
# Check the GPU request syntax in the current HPC-UGent documentation if the job is rejected.
#PBS -N dk_gpu_phase0
#PBS -l nodes=1:ppn=8:gpus=1
#PBS -l walltime=02:00:00
#PBS -j oe

set -euo pipefail
cd "${PBS_O_WORKDIR:-$(pwd)}"
JULIA="${JULIA:-$HOME/.juliaup/bin/julia}"
export JULIA_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=8            # the CPU side uses the 8 cores the sweeps get

# Instantiate on the GPU node, so CUDA.jl picks the runtime that matches the node's driver
$JULIA --project=bench/gpu -e 'using Pkg; Pkg.instantiate(); using CUDA; CUDA.versioninfo()'
$JULIA --project=bench/gpu bench/gpu/gpu_benchmark.jl bench/gpu/data/*.jld2 | tee "bench/gpu/data/result_$(hostname)_$(date +%Y%m%d-%H%M).txt"
