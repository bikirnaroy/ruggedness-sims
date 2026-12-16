#!/bin/bash
# Solvent memory kernel runs in explicit TIP3P water (Fig 4a): particle restrained at the
# barrier top, 20 independent trajectories of 4 ps (dt = 0.2 fs, every step saved).
#
# Viscosity is set by the water-oxygen mass scale:
#     eta/eta0 = 1, 1.4, 2, 2.5   ->   mass_scale = 1, 1.96, 4, 6.25
# Set mass_scale below and run once per value, in a separate folder for each.
#
# Example SLURM header (edit for your cluster):
#SBATCH --job-name=tip3p_kernel
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:1
#SBATCH -N 1

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/simulate_tip3p_kernel.py"
PYTHON=${PYTHON:-python3}       # e.g. PYTHON="conda run -n openmm python3"
mass_scale=4.0
logfile=simulation_batch.log

echo " " > $logfile
for i in {1..20}; do
    mkdir -p traj_$i
    (cd traj_$i && $PYTHON "$SCRIPT" --mass_scale $mass_scale --seed $i >> ../$logfile)
    echo "SIMULATION $i COMPLETED" >> $logfile
done
