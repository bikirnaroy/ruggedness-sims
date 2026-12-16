"""
Solvent memory kernel runs in explicit TIP3P water (Fig 4a).

Same system as simulate_tip3p.py (3 nm TIP3P box, one uncharged LJ particle, rugged double
well along x with a = 3 nm, b = 0.25 nm, V0 = 9 kJ/mol, eps = scale_epsilon * 2.5 kJ/mol,
omega = 20). After minimisation, the particle is moved to the barrier top x = 1.5 nm and held
there by a harmonic restraint 0.5*kappa*(x - 1.5)^2 (force group 1), equilibrated for n_equil
steps, then run for nsteps with every step saved.

Viscosity is set by scaling every water oxygen mass by mass_scale (eta/eta0 = sqrt(mass_scale)).
Nose-Hoover thermostat (300 K, 1 ps^-1), dt = 0.2 fs, HBonds constrained, cutoff 1.0 nm.

Output: trajectory.npz with, for the toy particle,
    positions   (n_frames, 1, 3) nm
    velocities  (n_frames, 1, 3) nm/ps
    forces      (n_frames, 1, 3) kJ/mol/nm, force group 0 (all forces except the restraint)
    times       (n_frames,)      ps

Usage (one trajectory):
    python simulate_tip3p_kernel.py --mass_scale 4.0 --seed 3
"""
import argparse
import numpy as np
from openmm import *
from openmm.app import *
from openmm.unit import *

p = argparse.ArgumentParser()
p.add_argument("--mass_scale", type=float, default=1.0, help="factor applied to every water oxygen mass")
p.add_argument("--scale_epsilon", type=float, default=1.0, help="roughness amplitude in units of 2.5 kJ/mol")
p.add_argument("--omega", type=float, default=20.0, help="roughness frequency")
p.add_argument("--kappa", type=float, default=8000.0, help="TS restraint stiffness (kJ/mol/nm^2)")
p.add_argument("--nsteps", type=int, default=20000, help="production steps of 0.2 fs (default 4 ps)")
p.add_argument("--n_equil", type=int, default=10000, help="equilibration steps at the TS")
p.add_argument("--seed", type=int, default=0, help="seed for initial velocities (0 = random)")
p.add_argument("--platform", type=str, default="CUDA", help="OpenMM platform (default CUDA, mixed precision)")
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
        # Request only force group 0
        system_state = simulation.context.getState(getForces=True, groups={0})
        frc = system_state.getForces(asNumpy=True).value_in_unit(kilojoule_per_mole / nanometer)
        if self.atom_indices is not None:
            pos = pos[self.atom_indices]
            vel = vel[self.atom_indices]
            frc = frc[self.atom_indices]
        positions.append(pos)
        velocities.append(vel)
        forces.append(frc)
        times.append(simulation.context.getTime().value_in_unit(picosecond))


# =========================
# PARAMETERS
# =========================
temperature = 300 * kelvin
timestep = 0.2 * femtosecond
nsteps = args.nsteps
n_equil = args.n_equil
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

rug_force = CustomExternalForce("eps*cos(k*((x-a/2)/b))")
eps = args.scale_epsilon * 2.5 * kilojoule_per_mole
rug_force.addGlobalParameter("eps", eps)
rug_force.addGlobalParameter("k", args.omega)
rug_force.addGlobalParameter("a", a)
rug_force.addGlobalParameter("b", b)
rug_force.addParticle(toy_index, [])
system.addForce(rug_force)

# =========================
# INTEGRATOR, PLATFORM, SIMULATION
# =========================
collisionfrequency = 1.0 / picosecond
integrator = NoseHooverIntegrator(temperature, collisionfrequency, timestep)

platform = Platform.getPlatformByName(args.platform)
platform_props = {"Precision": "mixed"} if args.platform in ("CUDA", "OpenCL") else {}

simulation = Simulation(water_modeller.topology, system, integrator, platform, platform_props)
simulation.context.setPositions(positions)
simulation.context.setVelocitiesToTemperature(temperature, args.seed)
print("Running on", simulation.context.getPlatform().getName())

positions = []
velocities = []
forces = []
times = []

print(toy_index)
print("Minimizing...")
simulation.minimizeEnergy()

# =========================
# MOVE THE PARTICLE TO THE TS AND RESTRAIN IT
# =========================
pos = simulation.context.getState(getPositions=True).getPositions(asNumpy=True)
pos[toy_index] = Vec3(1.5, 2.0, 2.0) * nanometer
simulation.context.setPositions(pos)

ts_restraint = CustomExternalForce("0.5*kappa*(x-x0)^2")
ts_restraint.addGlobalParameter("kappa", args.kappa * kilojoule_per_mole / nanometer**2)
ts_restraint.addGlobalParameter("x0", 1.5 * nanometer)
ts_restraint.addParticle(toy_index, [])
ts_restraint.setForceGroup(1)
system.addForce(ts_restraint)

print("Equilibrating...")
simulation.context.reinitialize(preserveState=True)
simulation.step(n_equil)

# =========================
# REPORTERS AND RUN
# =========================
simulation.reporters.append(StateDataReporter("simulation.log", 1000, time=True, step=True,
                                              temperature=True, potentialEnergy=True))
simulation.reporters.append(NPZReporter(reportInterval=1, atom_indices=[toy_index]))

print("Running simulation...")
simulation.step(nsteps)
print("Done.")

np.savez_compressed(
    "trajectory.npz",
    positions=np.array(positions),
    velocities=np.array(velocities),
    forces=np.array(forces),
    times=np.array(times),
)
