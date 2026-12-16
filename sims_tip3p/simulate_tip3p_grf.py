"""
GRF-rough double well for a single LJ particle in explicit TIP3P water (OpenMM), Fig 4.

A 3 x 3 x 3 nm periodic TIP3P box with one uncharged LJ particle (m = 12 amu,
sigma = 0.3 nm, epsilon_LJ = 0.5 kJ/mol). Only the particle's x feels the external potential

    V(x) = V0/b^4 * ((x - a/2)^2 - b^2)^2
           + eps * sqrt(2/M) * sum_j cos(K_j * (x - a/2)/b + Theta_j)

    K_j ~ N(mu = 20, sigma = 10), Theta_j ~ U(0, 2 pi), M = 100, drawn with np.random.seed(rseed).
    rseed = 115 is the landscape used throughout the paper (same as ../sims_1d/grf, kbar = 20, c = 0.5).

with V0 = 9 kJ/mol, a = 3 nm (barrier at the box centre), b = 0.25 nm, so the wells sit at
x = 1.25 and 1.75 nm. The particle starts at x0 = 1.25 nm (left well).
eps = scale_epsilon * 2.5 kJ/mol (2.5 kJ/mol ~ 1 k_BT at 300 K).

Solvent viscosity is changed by scaling the oxygen mass of every water by mass_scale.
Nose-Hoover thermostat (300 K, collision frequency 1 ps^-1), dt = 2 fs by default, HBonds constrained,
periodic cutoff 1.0 nm. Energy is minimised before the run.

Output: trajectory.npz with the toy particle's
    positions   (n_frames, 1, 3) nm
    velocities  (n_frames, 1, 3) nm/ps
    times       (n_frames,)      ps
saved every 1000 steps (2 ps at dt = 2 fs).

Usage (one trajectory):
    python simulate_tip3p_grf.py --mass_scale 4.0 --dt 2 --nsteps 50000000 --seed 3
"""
import argparse
import numpy as np
from openmm import *
from openmm.app import *
from openmm.unit import *

p = argparse.ArgumentParser()
p.add_argument("--mass_scale", type=float, default=1.0, help="factor applied to every water oxygen mass")
p.add_argument("--scale_epsilon", type=float, default=1.0, help="roughness amplitude in units of 2.5 kJ/mol")
p.add_argument("--rseed", type=int, default=115, help="seed that generates the GRF landscape")
p.add_argument("--dt", type=float, default=2.0, help="timestep in fs")
p.add_argument("--nsteps", type=int, default=50000000, help="number of steps")
p.add_argument("--seed", type=int, default=0, help="seed for initial velocities (0 = random)")
args = p.parse_args()


class NPZReporter:
    def __init__(self, reportInterval, atom_indices=None):
        self.reportInterval = reportInterval
        self.atom_indices = atom_indices

    def describeNextReport(self, simulation):
        return (self.reportInterval, True, True, False, False)

    def report(self, simulation, state):
        pos = state.getPositions(asNumpy=True).value_in_unit(nanometer)
        vel = state.getVelocities(asNumpy=True).value_in_unit(nanometer / picosecond)
        if self.atom_indices is not None:
            pos = pos[self.atom_indices]
            vel = vel[self.atom_indices]
        positions.append(pos)
        velocities.append(vel)
        times.append(simulation.context.getTime().value_in_unit(picosecond))


# =========================
# PARAMETERS
# =========================
temperature = 300 * kelvin
timestep = args.dt * femtosecond
nsteps = args.nsteps
scale_factor = args.mass_scale
# Toy particle parameters
mass = 12 * amu
sigma = 0.3 * nanometer
epsilon = 0.5 * kilojoule_per_mole
charge = 0.0 * elementary_charge

# =========================
# WATER BOX
# =========================
forcefield = ForceField('tip3p.xml')
water_modeller = Modeller(Topology(), [])
water_modeller.addSolvent(forcefield, model='tip3p', boxSize=Vec3(3.0, 3.0, 3.0) * nanometer)

system = forcefield.createSystem(
    water_modeller.topology,
    nonbondedMethod=CutoffPeriodic,
    nonbondedCutoff=1.0 * nanometer,
    constraints=HBonds
)

for atom in water_modeller.topology.atoms():
    if atom.element == element.oxygen:
        system.setParticleMass(atom.index, scale_factor * system.getParticleMass(atom.index))

# =========================
# TOY PARTICLE
# =========================
toy_index = system.addParticle(mass)
chain = water_modeller.topology.addChain()
res = water_modeller.topology.addResidue("TOY", chain)
water_modeller.topology.addAtom("C", element.carbon, res)

nonbonded = None
for force in system.getForces():
    if isinstance(force, NonbondedForce):
        nonbonded = force
        break
if nonbonded is None:
    raise RuntimeError("No NonbondedForce found")
nonbonded.addParticle(charge, sigma, epsilon)

x0 = 1.25 * nanometer
positions = list(water_modeller.positions)
positions.append(Vec3(x0.value_in_unit(nanometer), 2.0, 2.0) * nanometer)

# =========================
# RUGGED DOUBLE WELL
# =========================
dw_force = CustomExternalForce("(V0/(b^4))*((x-a/2)^2 - b^2)^2")
V0 = 9.0 * kilojoule_per_mole
a = 3.0 * nanometer
b = 0.25 * nanometer
dw_force.addGlobalParameter("V0", V0)
dw_force.addGlobalParameter("a", a)
dw_force.addGlobalParameter("b", b)
dw_force.addParticle(toy_index, [])
system.addForce(dw_force)

M = 100
epsilon = args.scale_epsilon * 2.5  # kJ/mol
mu = 20.0
sigma = 10.0
prefac = epsilon * np.sqrt(2 / M)

np.random.seed(args.rseed)
K = np.random.normal(loc=mu, scale=sigma, size=M)
Theta = np.random.uniform(low=0, high=2 * np.pi, size=M)

rug_expr = f"{prefac}*(" + "+".join(f"cos({k}*((x-a/2)/b)+{theta})" for k, theta in zip(K, Theta)) + ")"
print(rug_expr)

rug_force = CustomExternalForce(rug_expr)
rug_force.addGlobalParameter("a", a)
rug_force.addGlobalParameter("b", b)
rug_force.addParticle(toy_index, [])
system.addForce(rug_force)

# =========================
# INTEGRATOR AND SIMULATION
# =========================
collisionfrequency = 1.0 / picosecond
integrator = NoseHooverIntegrator(temperature, collisionfrequency, timestep)

simulation = Simulation(water_modeller.topology, system, integrator)
simulation.context.setPositions(positions)
simulation.context.setVelocitiesToTemperature(temperature, args.seed)

positions = []
velocities = []
times = []

print(toy_index)
print("Minimizing...")
simulation.minimizeEnergy()

simulation.reporters.append(StateDataReporter("simulation.log", 1000, time=True, step=True,
                                              temperature=True, potentialEnergy=True))
simulation.reporters.append(NPZReporter(reportInterval=1000, atom_indices=[toy_index]))

print("Running simulation...")
simulation.step(nsteps)
print("Done.")

np.savez_compressed(
    "trajectory.npz",
    positions=np.array(positions),
    velocities=np.array(velocities),
    times=np.array(times),
)
