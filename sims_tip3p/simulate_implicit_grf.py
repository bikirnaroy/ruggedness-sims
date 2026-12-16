"""
Implicit-solvent (Langevin) counterpart of the GRF TIP3P runs (Fig 4).

Same external potential and geometry as simulate_tip3p_grf.py, but no water:

    V(x) = V0/b^4 * ((x - a/2)^2 - b^2)^2
           + eps * sqrt(2/M) * sum_j cos(K_j * (x - a/2)/b + Theta_j)

    K_j ~ N(mu = 20, sigma = 10), Theta_j ~ U(0, 2 pi), M = 100, drawn with np.random.seed(rseed).
    rseed = 115 is the landscape used throughout the paper (same as ../sims_1d/grf, kbar = 20, c = 0.5).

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
    python simulate_implicit_grf.py -dt 1 -scale_friction 2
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
    print("Usage: simulate_implicit_grf.py [-options]")
    print("Options:")
    print("-dt: Simulation timestep in fs (default 1)")
    print("-scale_friction: Scale the friction (25 ps^-1) of the Langevin integrator by this factor (default 1)")
    print("-scale_epsilon: Roughness amplitude in units of 2.5 kJ/mol (default 1)")
    print("-rseed: Seed that generates the GRF landscape (default 115)")
    print("-nsteps: Number of simulation steps (default 50000000)")
    print("-n_replicas: Number of replicas (default 1000)")
    print("-seed: Random seed for velocities and Langevin noise (default 0 = random)")


dt = 1.0
fric_scale = 1.0
eps_scale = 1.0
nsteps = 50000000
n_replicas = 1000
seed = 0
rseed = 115

n_args = len(sys.argv)
if n_args >= 2:
    for i in range(1, n_args):
        if sys.argv[i] == "-dt":
            dt = float(sys.argv[i + 1])
        if sys.argv[i] == "-scale_friction":
            fric_scale = float(sys.argv[i + 1])
        if sys.argv[i] == "-scale_epsilon":
            eps_scale = float(sys.argv[i + 1])
        if sys.argv[i] == "-nsteps":
            nsteps = int(sys.argv[i + 1])
        if sys.argv[i] == "-n_replicas":
            n_replicas = int(sys.argv[i + 1])
        if sys.argv[i] == "-seed":
            seed = int(sys.argv[i + 1])
        if sys.argv[i] == "-rseed":
            rseed = int(sys.argv[i + 1])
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

# GRF roughness on top of it
M = 100
epsilon = eps_scale * 2.5  # kJ/mol
mu = 20.0
sigma = 10.0
prefac = epsilon * np.sqrt(2 / M)

np.random.seed(rseed)
K = np.random.normal(loc=mu, scale=sigma, size=M)
Theta = np.random.uniform(low=0, high=2 * np.pi, size=M)

rug_expr = f"{prefac}*(" + "+".join(f"cos({k}*((x-a/2)/b)+{theta})" for k, theta in zip(K, Theta)) + ")"
print(rug_expr)

rug_force = CustomExternalForce(rug_expr)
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
