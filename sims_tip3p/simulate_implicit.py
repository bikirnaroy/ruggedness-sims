"""
Implicit-solvent (Langevin) counterpart of the TIP3P runs (Fig 4).

Same external potential and geometry as simulate_tip3p.py, but no water:

    V(x) = V0/b^4 * ((x - a/2)^2 - b^2)^2  +  eps * cos(omega * (x - a/2)/b)

V0 = 9 kJ/mol, a = 3 nm, b = 0.25 nm (wells at x = 1.25 and 1.75 nm), m = 12 amu, T = 300 K.
n_replicas independent particles start at x0 = 1.25 nm. Only x feels the potential.
eps = scale_epsilon * 2.5 kJ/mol (2.5 kJ/mol ~ 1 k_BT at 300 K).
Friction = 25 * scale_friction ps^-1.

Output: trajectory.npz with
    positions   (n_frames, n_replicas, 3) nm
    velocities  (n_frames, n_replicas, 3) nm/ps
    times       (n_frames,)               ps
saved every 1000 steps (1 ps at dt = 1 fs).

Usage:
    python simulate_implicit.py -dt 1 -scale_friction 2
"""
from openmm import *
from openmm.app import *
from openmm.unit import *
import numpy as np
import sys


class NPZReporter:
    def __init__(self, reportInterval):
        self.reportInterval = reportInterval

    def describeNextReport(self, simulation):
        return (self.reportInterval, True, True, False, False)

    def report(self, simulation, state):
        positions.append(state.getPositions(asNumpy=True).value_in_unit(nanometer))
        velocities.append(state.getVelocities(asNumpy=True).value_in_unit(nanometer / picosecond))
        times.append(simulation.context.getTime().value_in_unit(picosecond))


def disp_usage():
    print("Usage: simulate_implicit.py [-options]")
    print("Options:")
    print("-dt: Simulation timestep in fs (default 1)")
    print("-scale_friction: Scale the friction (25 ps^-1) of the Langevin integrator by this factor (default 1)")
    print("-scale_epsilon: Roughness amplitude in units of 2.5 kJ/mol (default 1)")
    print("-omega: Roughness frequency (default 20)")
    print("-nsteps: Number of simulation steps (default 50000000)")
    print("-n_replicas: Number of replicas (default 1000)")
    print("-seed: Random seed for velocities and Langevin noise (default 0 = random)")


dt = 1.0
fric_scale = 1.0
eps_scale = 1.0
k = 20
nsteps = 50000000
n_replicas = 1000
seed = 0

n_args = len(sys.argv)
if n_args >= 2:
    for i in range(1, n_args):
        if sys.argv[i] == "-dt":
            dt = float(sys.argv[i + 1])
        if sys.argv[i] == "-scale_friction":
            fric_scale = float(sys.argv[i + 1])
        if sys.argv[i] == "-scale_epsilon":
            eps_scale = float(sys.argv[i + 1])
        if sys.argv[i] == "-omega":
            k = float(sys.argv[i + 1])
        if sys.argv[i] == "-nsteps":
            nsteps = int(sys.argv[i + 1])
        if sys.argv[i] == "-n_replicas":
            n_replicas = int(sys.argv[i + 1])
        if sys.argv[i] == "-seed":
            seed = int(sys.argv[i + 1])
else:
    disp_usage()
    sys.exit(0)


system = System()
topology = Topology()
chain = topology.addChain()
res = topology.addResidue("TOY", chain)

for i in range(n_replicas):
    topology.addAtom(f"C{i}", element=element.carbon, residue=res)

mass = 12 * amu
for i in range(n_replicas):
    system.addParticle(mass)

# Double-well potential
dw_force = CustomExternalForce("(V0/(b^4))*((x-a/2)*(x-a/2)-b*b)^2")

V0 = 9.0 * kilojoule_per_mole
a = 3.0 * nanometer
b = 0.25 * nanometer
x0 = 1.25 * nanometer

dw_force.addGlobalParameter("V0", V0)
dw_force.addGlobalParameter("a", a)
dw_force.addGlobalParameter("b", b)
for i in range(n_replicas):
    dw_force.addParticle(i, [])
system.addForce(dw_force)

# Cosine roughness on top of it
rug_force = CustomExternalForce("eps*cos(k*((x-a/2)/b))")
eps = eps_scale * 2.5 * kilojoule_per_mole
rug_force.addGlobalParameter("eps", eps)
rug_force.addGlobalParameter("k", k)
rug_force.addGlobalParameter("a", a)
rug_force.addGlobalParameter("b", b)
for i in range(n_replicas):
    rug_force.addParticle(i, [])
system.addForce(rug_force)

temperature = 300 * kelvin
friction = 25 * fric_scale / picosecond
timestep = dt * femtosecond

integrator = LangevinIntegrator(temperature, friction, timestep)
integrator.setRandomNumberSeed(seed)
simulation = Simulation(topology, system, integrator)

simulation.context.setPositions([[x0, 0 * nanometer, 0 * nanometer] for i in range(n_replicas)])
simulation.context.setVelocitiesToTemperature(temperature, seed)

positions = []
velocities = []
times = []

simulation.reporters.append(StateDataReporter("simulation.log", 1000, step=True, time=True,
                                              potentialEnergy=True, temperature=True))
simulation.reporters.append(NPZReporter(reportInterval=1000))

simulation.step(nsteps)

np.savez_compressed(
    "trajectory.npz",
    positions=np.array(positions),
    velocities=np.array(velocities),
    times=np.array(times),
)
