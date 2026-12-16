#!/bin/bash
# GRF double well: roughness-amplitude sweep (Fig 3c, 3e), kbar = 20, c = 0.5 (script defaults).
# eps in units of 2.5 kJ/mol (~k_BT); eta = friction / 50 ps^-1. 1000 replicas, frames every 1 ps.
# Run length (dt = 1 fs): 50 ns for eps <= 2, 300 ns for eps = 2.5 and 3 (slow crossings).
#
# Landscape seed: rseed = 115 is the landscape shown in Fig 3c.
# The seed spread in Fig 3e uses nine more landscapes. To generate them, set rseed below to
#     568, 2684, 3256, 6554, 6609, 7221, 8465, 9327, 9435
# and run this script once per seed, in a separate folder for each.
#
# Example SLURM header (edit for your cluster):
#SBATCH --job-name=grf_eps_sweep
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:1
#SBATCH -N 1

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/simulate.py"
PYTHON=${PYTHON:-python3}       # e.g. PYTHON="conda run -n openmm python3"
rseed=115

for eps in 0 0.5 1 1.5 2 2.5 3; do
    case $eps in 2.5|3) nsteps=300000000 ;; *) nsteps=50000000 ;; esac
    for eta in 1 1.4 2 2.5 3 4 5 6 8 10; do
        d=eps_${eps}kbT/eta_${eta}
        mkdir -p "$d"
        (cd "$d" && $PYTHON "$SCRIPT" -dt 1 -scale_friction $eta -rseed $rseed -scale_epsilon $eps -nsteps $nsteps)
    done
done
