#!/bin/bash
# Rugged double well in explicit TIP3P water (Fig 4), eps = 1 (x 2.5 kJ/mol), omega = 20.
# 20 independent trajectories of 50M steps at one viscosity. The paper used 100 per viscosity
# (traj_1 ... traj_100, run as five batches of 20: change the range of the loop for each batch).
# The timestep scales with viscosity: dt (fs) = eta/eta0 = 1, 1.4, 2, 2.5.
#
# Viscosity is set by the water-oxygen mass scale:
#     eta/eta0 = 1, 1.4, 2, 2.5   ->   mass_scale = 1, 1.96, 4, 6.25
# The paper's runs used one folder per viscosity; set mass_scale below and run once per
# value, in a separate folder for each.
#
# Smooth-PES series (Fig 4b): same script with --scale_epsilon 0, in a separate folder.
#
# Example SLURM header (edit for your cluster):
#SBATCH --job-name=tip3p
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:1
#SBATCH -N 1

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/simulate_tip3p.py"
PYTHON=${PYTHON:-python3}       # e.g. PYTHON="conda run -n openmm python3"
mass_scale=4.0
dt=2
logfile=simulation_batch.log

echo " " > $logfile
for i in {1..20}; do
    mkdir -p traj_$i
    (cd traj_$i && $PYTHON "$SCRIPT" --mass_scale $mass_scale --dt $dt --scale_epsilon 1 --omega 20 \
        --nsteps 50000000 --seed $i >> ../$logfile)
    echo "SIMULATION $i COMPLETED" >> $logfile
done
