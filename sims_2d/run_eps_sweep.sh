#!/bin/bash
# 2D hidden-coordinate model: roughness sweep (Fig 5a, 5c), omega = 10, k = 80 kJ/mol/nm^2.
# eps in k_BT (sets lam = 2*sqrt(eps*kT*k)); eta = x friction / 50 ps^-1.
# y friction is viscosity independent: gamma_y = gamma_int (scale_y_friction = 0).
# 1000 replicas, dt = 2 fs, frames every 1000 steps = 2 ps.
# Run length: 100 ns (50M steps) for eps <= 2, 300 ns (150M steps) for eps = 2.5 and 3.
#
# gamma_y: the main results (Fig 5) use gamma_int = 0. The other y-friction series
# (Fig 5c and SI) were generated with the same script, setting gamma_int below to
#     2, 5, 10, 20, 50, 100   (ps^-1)
# and running once per value, in a separate folder for each.
#
# Example SLURM header (edit for your cluster):
#SBATCH --job-name=2d_eps_sweep
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:1
#SBATCH -N 1

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/simulate_2d.py"
PYTHON=${PYTHON:-python3}       # e.g. PYTHON="conda run -n openmm python3"
gamma_int=0

for eps in 0 0.5 1 1.5 2 2.5 3; do
    case $eps in 2.5|3) nsteps=150000000 ;; *) nsteps=50000000 ;; esac
    for eta in 1 1.4 2 2.5 3 4 5 6 8 10; do
        d=eps_${eps}kbT/eta_${eta}
        mkdir -p "$d"
        (cd "$d" && $PYTHON "$SCRIPT" --eps $eps --k 80 --scale_friction $eta --omega 10 \
            --scale_y_friction 0 --gamma_int $gamma_int --dt 2 --nsteps $nsteps)
    done
done
