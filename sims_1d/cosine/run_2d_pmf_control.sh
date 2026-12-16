#!/bin/bash
# 1D control for the 2D model (roughness-vs-memory decomposition):
#     V(x) = V_dw(x) - eps * cos(20 * (x - a/2)/b)
# This is the projected 2D PMF, V_dw - eps*(1 + cos(2*omega*(x-a/2)/b)) at omega = 10,
# up to a constant, but with no hidden coordinate (no memory).
# Uses the cosine script with a negative -scale_epsilon, which flips the sign of the cosine.
# eps in units of 2.5 kJ/mol (~k_BT); eta = friction / 50 ps^-1. 1000 replicas, frames every 1 ps.
# Run length (dt = 1 fs): 50 ns for eps <= 2, 300 ns for eps = 2.5 and 3.
#
# Example SLURM header (edit for your cluster):
#SBATCH --job-name=cos_2d_pmf_control
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:1
#SBATCH -N 1

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/simulate.py"
PYTHON=${PYTHON:-python3}       # e.g. PYTHON="conda run -n openmm python3"

for eps in 0 0.5 1 1.5 2 2.5 3; do
    case $eps in 2.5|3) nsteps=300000000 ;; *) nsteps=50000000 ;; esac
    for eta in 1 1.4 2 2.5 3 4 5 6 8 10; do
        d=eps_${eps}kbT/eta_${eta}
        mkdir -p "$d"
        (cd "$d" && $PYTHON "$SCRIPT" -dt 1 -scale_friction $eta -scale_epsilon -$eps -nsteps $nsteps -omega 20)
    done
done
