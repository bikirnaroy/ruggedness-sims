"""
1D double well with Gaussian-random-field (GRF) roughness, Langevin dynamics (OpenMM).

    V(x) = V0/b^4 * ((x - a/2)^2 - b^2)^2
           + eps * sqrt(2/M) * sum_{j=1..M} cos(K_j * (x - a/2)/b + Theta_j)

    K_j = kbar * (1 + c * z_j),  z_j ~ N(0, 1);   Theta_j ~ U(0, 2 pi);   M = 100.
    z and Theta are drawn (in that order) with np.random.seed(rseed), so one rseed fixes one
    landscape shape, and changing kbar squeezes that same shape in x (frequency sweep).
    kbar = 20, c = 0.5 is identical to the earlier K ~ N(20, 10) parameterisation.

n_replicas independent particles start in the left well at x0 = 0.25 nm.
Only x feels the potential; y and z diffuse freely and are not saved.

Units: nm, ps, kJ/mol, amu.  V0 = 9 kJ/mol, a = 1 nm, b = 0.25 nm, m = 12 amu, T = 300 K.
eps = scale_epsilon * 2.5 kJ/mol (2.5 kJ/mol ~ 1 k_BT at 300 K).
Friction = 50 * scale_friction ps^-1.

Output: trajectory.npz with
    positions  (n_frames, n_replicas) float16, x in nm
    times      (n_frames,)            float64, ps
Frames are saved every npz_stride steps (default 1000 = 1 ps at dt = 1 fs).

Usage:
    python simulate.py -dt 1 -scale_friction 2 -scale_epsilon 1.5 -rseed 115 -nsteps 50000000
    python simulate.py -dt 1 -scale_friction 2 -rseed 115 -kbar 40 -nsteps 50000000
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
        return (self.reportInterval, True, False, False, False)

    def report(self, simulation, state):
        positions.append(state.getPositions(asNumpy=True).value_in_unit(nanometer)[:, 0].astype(np.float16))
        times.append(simulation.context.getTime().value_in_unit(picosecond))


def disp_usage():
    print("Usage: simulate.py [-options]")
    print("Options:")
    print("-dt: Simulation timestep in fs (default 1)")
    print("-scale_friction: Scale the friction (50 ps^-1) of the Langevin integrator by this factor (default 1)")
    print("-scale_epsilon: Roughness amplitude in units of 2.5 kJ/mol (default 1)")
    print("-rseed: Random seed that generates the rugged landscape (default 0)")
    print("-kbar: Mean of the frequency distribution (default 20)")
    print("-c: Spread of the frequency distribution as a fraction of kbar (default 0.5)")
    print("-n_replicas: Number of replicas (default 1000)")
    print("-nsteps: Number of simulation steps (default 10000000)")
    print("-npz_stride: Save x every this many steps (default 1000)")
    print("-seed: Random seed for velocities and Langevin noise (default 0 = random)")
    print("-platform: OpenMM platform, e.g. CUDA, OpenCL, CPU (default: fastest available)")


dt = 1.0
fric_scale = 1.0
rseed = 0
eps_scale = 1
npz_stride = 1000
n_replicas = 1000
nsteps = 10000000
c = 0.5
kbar = 20
seed = 0
platform_name = None

n_args = len(sys.argv)
if n_args >= 2:
    for i in range(1, n_args):
        if sys.argv[i] == "-dt":
            dt = float(sys.argv[i + 1])
        if sys.argv[i] == "-scale_friction":
            fric_scale = float(sys.argv[i + 1])
        if sys.argv[i] == "-rseed":
            rseed = int(sys.argv[i + 1])
        if sys.argv[i] == "-scale_epsilon":
            eps_scale = float(sys.argv[i + 1])
        if sys.argv[i] == "-n_replicas":
            n_replicas = int(sys.argv[i + 1])
        if sys.argv[i] == "-nsteps":
            nsteps = int(sys.argv[i + 1])
        if sys.argv[i] == "-npz_stride":
            npz_stride = int(sys.argv[i + 1])
        if sys.argv[i] == "-kbar":
            kbar = float(sys.argv[i + 1])
        if sys.argv[i] == "-c":
            c = float(sys.argv[i + 1])
        if sys.argv[i] == "-seed":
            seed = int(sys.argv[i + 1])
        if sys.argv[i] == "-platform":
            platform_name = sys.argv[i + 1]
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
a = 1.0 * nanometer
b = 0.25 * nanometer
x0 = 0.25 * nanometer

dw_force.addGlobalParameter("V0", V0)
dw_force.addGlobalParameter("a", a)
dw_force.addGlobalParameter("b", b)
for i in range(n_replicas):
    dw_force.addParticle(i, [])
system.addForce(dw_force)

# GRF roughness on top of it
M = 100
epsilon = eps_scale * 2.5  # kJ/mol
prefac = epsilon * np.sqrt(2 / M)

np.random.seed(rseed)
z = np.random.normal(loc=0.0, scale=1.0, size=M)
K = kbar * (1 + c * z)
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
friction = 50 * fric_scale / picosecond
timestep = dt * femtosecond

integrator = LangevinIntegrator(temperature, friction, timestep)
integrator.setRandomNumberSeed(seed)
if platform_name:
    simulation = Simulation(topology, system, integrator, Platform.getPlatformByName(platform_name))
else:
    simulation = Simulation(topology, system, integrator)

simulation.context.setPositions([[x0, 0 * nanometer, 0 * nanometer] for i in range(n_replicas)])
simulation.context.setVelocitiesToTemperature(temperature, seed)

positions = []
times = []

simulation.reporters.append(StateDataReporter("simulation.log", 1000, step=True, time=True,
                                              potentialEnergy=True, temperature=True))
simulation.reporters.append(NPZReporter(reportInterval=npz_stride))

simulation.step(nsteps)

np.savez_compressed(
    "trajectory.npz",
    positions=np.array(positions),
    times=np.array(times),
)
