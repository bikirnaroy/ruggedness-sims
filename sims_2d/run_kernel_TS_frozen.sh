#!/bin/bash
# 2D model: memory kernel on x at the transition state (Fig 5b).
# x is frozen at the PMF maximum nearest a/2 (found by the script); y moves with gamma_y = 0.
# The force on x is saved every 20 steps (10 fs) for 50 ps; the kernel is its
# autocorrelation / (m kT), computed in analysis/.
# omega = 10, k = 80 kJ/mol/nm^2, dt = 0.5 fs, 1000 replicas.
# One run per eps: with x frozen and gamma_y = 0 the solvent viscosity never enters,
# so no viscosity loop is needed (results are identical for every --scale_friction).
#
# Example SLURM header (edit for your cluster):
#SBATCH --job-name=2d_kernel_frozen
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH -N 1

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/simulate_2d_TS_frozen.py"
PYTHON=${PYTHON:-python3}       # e.g. PYTHON="conda run -n openmm python3"

for eps in 0 0.5 1 1.5 2 2.5 3; do
    d=eps_${eps}kbT
    mkdir -p "$d"
    (cd "$d" && $PYTHON "$SCRIPT" --eps $eps --k 80 --omega 10 --scale_y_friction 0 \
        --dt 0.5 --nsteps 100000 --stride 20 --out trajectory_TS_frozen_PMF_max)
done
