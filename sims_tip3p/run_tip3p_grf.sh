#!/bin/bash
# GRF (seed 115) double well in explicit TIP3P water (Fig 4), eps = 1 (x 2.5 kJ/mol).
# 20 independent trajectories of 50M steps at one viscosity.
# The timestep scales with viscosity: dt (fs) = eta/eta0 = 1, 1.4, 2, 2.5.
#
# Viscosity is set by the water-oxygen mass scale:
#     eta/eta0 = 1, 1.4, 2, 2.5   ->   mass_scale = 1, 1.96, 4, 6.25
# The paper's runs used one folder per viscosity; set mass_scale below and run once per
# value, in a separate folder for each.
#
# Example SLURM header (edit for your cluster):
#SBATCH --job-name=tip3p_grf
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:1
#SBATCH -N 1

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/simulate_tip3p_grf.py"
PYTHON=${PYTHON:-python3}       # e.g. PYTHON="conda run -n openmm python3"
mass_scale=4.0
dt=2
logfile=simulation_batch.log

echo " " > $logfile
for i in {1..20}; do
    mkdir -p traj_$i
    (cd traj_$i && $PYTHON "$SCRIPT" --mass_scale $mass_scale --dt $dt --scale_epsilon 1 --rseed 115 \
        --nsteps 50000000 --seed $i >> ../$logfile)
    echo "SIMULATION $i COMPLETED" >> $logfile
done
