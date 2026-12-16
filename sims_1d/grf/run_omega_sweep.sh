#!/bin/bash
# GRF double well: roughness-frequency sweep (Fig 3d), eps = 1 (x 2.5 kJ/mol), c = 0.5.
# The same landscape shape (rseed = 115) is squeezed in x by changing kbar.
# eta = friction / 50 ps^-1. 1000 replicas x 50 ns (dt = 1 fs), frames every 1 ps.
#
# Example SLURM header (edit for your cluster):
#SBATCH --job-name=grf_omega_sweep
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:1
#SBATCH -N 1

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/simulate.py"
PYTHON=${PYTHON:-python3}       # e.g. PYTHON="conda run -n openmm python3"
rseed=115

for w in 10 20 40 80 160; do
    for eta in 1 1.4 2 2.5 3 4 5 6 8 10; do
        d=omega_${w}/eta_${eta}
        mkdir -p "$d"
        (cd "$d" && $PYTHON "$SCRIPT" -dt 1 -scale_friction $eta -rseed $rseed -kbar $w -nsteps 50000000)
    done
done
