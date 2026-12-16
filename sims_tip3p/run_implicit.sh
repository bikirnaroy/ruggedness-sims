#!/bin/bash
# Implicit-solvent (Langevin) counterpart of the TIP3P runs (Fig 4), eps = 1, omega = 20,
# same 3 nm geometry. Friction = 25 * eta ps^-1, eta/eta0 = 1, 1.4, 2, 2.5 (the TIP3P viscosities).
# 1000 replicas x 50 ns (dt = 1 fs), frames every 1 ps.
#
# Smooth-PES series (Fig 4b): same script with -scale_epsilon 0, in a separate folder.
#
# Example SLURM header (edit for your cluster):
#SBATCH --job-name=implicit
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:1
#SBATCH -N 1

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/simulate_implicit.py"
PYTHON=${PYTHON:-python3}       # e.g. PYTHON="conda run -n openmm python3"

for eta in 1 1.4 2 2.5; do
    mkdir -p eta_$eta
    (cd eta_$eta && $PYTHON "$SCRIPT" -dt 1 -scale_friction $eta -nsteps 50000000)
done
