"""
Memory kernel on x at the transition state of the 2D toy model, with x FROZEN.

Same model, flags and output keys as the production 2D script:
U(x,y) = V0/b^4 * ((x-a/2)^2 - b^2)^2 + 0.5*k*y^2 - lam*y*cos(omega*(x-a/2)/b)

x (and the unused z) are held exactly fixed at the TS by zeroing their velocities
inside the integrator; y evolves normally with friction g_y. The forces acting on x
are saved in fxy[...,0]; the kernel is their autocorrelation divided by m*kT.

Note on the TS: the PMF along x is F(x) = V_dw(x) - eps*(1 + cos(2*omega*(x-a/2)/b)),
so x = a/2 is a small dip on top of the barrier, where the coupling force on x
vanishes (sin(0) = 0). By default the TS is placed at the maximum of F instead.

Units: nm, ps, kJ/mol, amu.
"""
import argparse
import numpy as np
from openmm import (System, CustomExternalForce, CustomIntegrator, Vec3)
from openmm.app import Topology, Simulation, element
from openmm.unit import (kelvin, nanometer, picosecond, femtosecond, amu,
                         kilojoule_per_mole, MOLAR_GAS_CONSTANT_R)

p = argparse.ArgumentParser()
p.add_argument("--dt", type=float, default=2.0, help="timestep in fs")
p.add_argument("--scale_friction", type=float, default=1.0, help="solvent friction scale (eta/eta0)")
p.add_argument("--scale_y_friction", type=float, default=1.0, help="y solvent friction scale (eta/eta0)")
p.add_argument("--gamma0", type=float, default=50.0, help="baseline solvent friction (1/ps)")
p.add_argument("--gamma_int", type=float, default=0.0,
               help="Extra viscosity independent static friction on y (1/ps)")
p.add_argument("--k", type=float, default=80.0, help="y stiffness (kJ/mol/nm^2)")
p.add_argument("--eps", type=float, default=0.72, help="induced roughness eps in units of kT; sets lam = 2*sqrt(eps*kT*k)")
p.add_argument("--omega", type=float, default=6.0, help="dimensionless; roughness has wavenumber 2*omega")
p.add_argument("--x_ts", type=float, default=None,
               help="position (nm) to freeze x at; default = maximum of the PMF near a/2")
p.add_argument("--nsteps", type=int, default=25_000, help="production steps (default 50 ps at 2 fs)")
p.add_argument("--nequil", type=int, default=0, help="steps discarded before recording")
p.add_argument("--nrep", type=int, default=1000)
p.add_argument("--stride", type=int, default=5, help="save every N steps (kernel needs ~10 fs)")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--out", type=str, default="kernel_frozen")
args = p.parse_args()

T = 300.0
kT = (MOLAR_GAS_CONSTANT_R * T * kelvin).value_in_unit(kilojoule_per_mole)  # 2.494 kJ/mol
V0, a, b = 9.0, 1.0, 0.25
k = args.k
lam = 2.0 * np.sqrt(args.eps * kT * k)
eps_kJ = lam**2 / (4 * k)
mass = 12.0


def find_x_ts():
    # maximum of the PMF F(x) near the barrier top, and the barrier frequency there
    s = np.linspace(-b / 2, b / 2, 200_001)
    F = V0 / b**4 * (s**2 - b**2)**2 - eps_kJ * (1 + np.cos(2 * args.omega * s / b))
    i = np.argmax(F)
    d2F = np.gradient(np.gradient(F, s), s)[i]
    return a / 2 + s[i], np.sqrt(abs(d2F) / mass)


x_ts_auto, omega_b = find_x_ts()
x_ts = x_ts_auto if args.x_ts is None else args.x_ts
coupling = np.sin(args.omega * (x_ts - a / 2) / b)
print(f"kT={kT:.3f} kJ/mol  k={k}  lam={lam:.2f}  eps={eps_kJ:.3f} kJ/mol = {eps_kJ/kT:.2f} kT")
print(f"x frozen at {x_ts:.5f} nm  (PMF maximum at {x_ts_auto:.5f} nm, barrier freq {omega_b:.1f} 1/ps)")
print(f"sin(omega*(x_ts-a/2)/b) = {coupling:.3f}   (0 means y exerts no force on x here)")

topology = Topology()
chain = topology.addChain()
res = topology.addResidue("TOY", chain)
system = System()
for i in range(args.nrep):
    topology.addAtom(f"C{i}", element.carbon, res)
    system.addParticle(mass * amu)

dw = CustomExternalForce("(V0/(b^4))*((x-a/2)^2-b^2)^2")
for n, v in (("V0", V0), ("a", a), ("b", b)):
    dw.addGlobalParameter(n, v)

orth = CustomExternalForce("0.5*k*y*y")
orth.addGlobalParameter("k", k)

coupl = CustomExternalForce("-lam*y*cos(omega*(x-a/2)/b)")
coupl.addGlobalParameter("lam", lam)
coupl.addGlobalParameter("omega", args.omega)
coupl.addGlobalParameter("a", a)
coupl.addGlobalParameter("b", b)

for f in (dw, orth, coupl):
    for i in range(args.nrep):
        f.addParticle(i, [])
    system.addForce(f)

# BAOAB Langevin with per-direction friction; mask = 0 freezes a direction exactly
integrator = CustomIntegrator(args.dt * femtosecond)
integrator.addGlobalVariable("kT", kT)
integrator.addPerDofVariable("gam", 0.0)
integrator.addPerDofVariable("mask", 0.0)
integrator.addComputePerDof("v", "mask*(v + 0.5*dt*f/m)")
integrator.addComputePerDof("x", "x + 0.5*dt*v")
integrator.addComputePerDof("v", "mask*(exp(-gam*dt)*v + sqrt(kT/m*(1-exp(-2*gam*dt)))*gaussian)")
integrator.addComputePerDof("x", "x + 0.5*dt*v")
integrator.addComputePerDof("v", "mask*(v + 0.5*dt*f/m)")
integrator.setRandomNumberSeed(args.seed)

g_solvent = args.gamma0 * args.scale_friction
g_y = max(0.0, args.gamma0 * args.scale_y_friction + args.gamma_int)
integrator.setPerDofVariableByName("gam", [Vec3(g_solvent, g_y, g_solvent) for _ in range(args.nrep)])
integrator.setPerDofVariableByName("mask", [Vec3(0.0, 1.0, 0.0) for _ in range(args.nrep)])

sim = Simulation(topology, system, integrator)
# start y from its equilibrium distribution at x_ts
rng = np.random.default_rng(args.seed)
y0 = (lam / k) * np.cos(args.omega * (x_ts - a / 2) / b) + rng.normal(0, np.sqrt(kT / k), args.nrep)
sim.context.setPositions([Vec3(x_ts, y, 0.0) for y in y0])
sim.context.setVelocitiesToTemperature(T * kelvin, args.seed)
vel = sim.context.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(nanometer / picosecond)
sim.context.setVelocities([Vec3(0.0, v[1], 0.0) for v in vel])   # x and z start at rest

if args.nequil > 0:
    sim.step(args.nequil)

nframes = args.nsteps // args.stride
xy = np.zeros((nframes, args.nrep, 2), dtype=np.float32)
fxy = np.zeros((nframes, args.nrep, 2), dtype=np.float32)
t = np.zeros(nframes)
for fr in range(nframes):
    sim.step(args.stride)
    st = sim.context.getState(getPositions=True, getForces=True)
    pos = st.getPositions(asNumpy=True).value_in_unit(nanometer)
    frc = st.getForces(asNumpy=True).value_in_unit(kilojoule_per_mole / nanometer)
    xy[fr] = pos[:, :2]
    fxy[fr] = frc[:, :2]
    t[fr] = (fr + 1) * args.stride * args.dt / 1000.0  # ps

drift = np.abs(xy[:, :, 0] - x_ts).max()
print(f"max deviation of x from x_ts: {drift:.2e} nm (should be ~0)")

np.savez_compressed(f"{args.out}.npz", xy=xy, fxy=fxy, times=t, lam=lam, k=k, omega=args.omega,
                    gamma_x=g_solvent, gamma_y=g_y, dt_fs=args.dt, x_ts=x_ts, omega_b=omega_b,
                    mass=mass, kT=kT, method="frozen")
print("done")
