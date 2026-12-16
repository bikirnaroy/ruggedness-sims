"""
2D toy model: double well in x, hidden harmonic coordinate y, coupling -lam*y*cos(omega*(x-a/2)/b).

U(x,y) = V0/b^4 * ((x-a/2)^2 - b^2)^2 + 0.5*k*y^2 - lam*y*cos(omega*(x-a/2)/b)

Integrating out y gives (Boltzmann average) an induced roughness on x:
    F(x) = V_dw(x) - eps - eps*cos(2*omega*(x-a/2)/b),   eps = lam^2 / (4k)

All numbers below are in OpenMM native units: nm, ps, kJ/mol, amu.
    k    : kJ/mol/nm^2
    lam  : kJ/mol/nm
    omega: dimensionless (cos argument is omega*(x-a/2)/b)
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
p.add_argument("--nsteps", type=int, default=10_000_000)
p.add_argument("--nrep", type=int, default=1000)
p.add_argument("--stride", type=int, default=1000)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--out", type=str, default="trajectory")
args = p.parse_args()

T = 300.0
kT = (MOLAR_GAS_CONSTANT_R * T * kelvin).value_in_unit(kilojoule_per_mole)  # 2.494 kJ/mol
V0, a, b = 9.0, 1.0, 0.25            # kJ/mol, nm, nm (barrier at a/2, wells at a/2 +- b)
k = args.k
lam = 2.0 * np.sqrt(args.eps * kT * k)
print(f"kT={kT:.3f} kJ/mol  k={k}  lam={lam:.2f}  eps={lam**2/(4*k):.3f} kJ/mol = {lam**2/(4*k)/kT:.2f} kT")

topology = Topology()
chain = topology.addChain()
res = topology.addResidue("TOY", chain)
system = System()
for i in range(args.nrep):
    topology.addAtom(f"C{i}", element.carbon, res)
    system.addParticle(12 * amu)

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

# BAOAB Langevin with a separate friction for each Cartesian direction
integrator = CustomIntegrator(args.dt * femtosecond)
integrator.addGlobalVariable("kT", kT)
integrator.addPerDofVariable("gam", 0.0)
integrator.addComputePerDof("v", "v + 0.5*dt*f/m")
integrator.addComputePerDof("x", "x + 0.5*dt*v")
integrator.addComputePerDof("v", "exp(-gam*dt)*v + sqrt(kT/m*(1-exp(-2*gam*dt)))*gaussian")
integrator.addComputePerDof("x", "x + 0.5*dt*v")
integrator.addComputePerDof("v", "v + 0.5*dt*f/m")
integrator.setRandomNumberSeed(args.seed)

g_solvent = args.gamma0 * args.scale_friction
g_y = args.gamma0 * args.scale_y_friction + args.gamma_int
gam = [Vec3(g_solvent, g_y, g_solvent) for _ in range(args.nrep)]
integrator.setPerDofVariableByName("gam", gam)

sim = Simulation(topology, system, integrator)
x0 = a / 2 - b
# start y from its equilibrium distribution at x0
rng = np.random.default_rng(args.seed)
y0 = (lam / k) * np.cos(args.omega * (x0 - a / 2) / b) + rng.normal(0, np.sqrt(kT / k), args.nrep)
sim.context.setPositions([Vec3(x0, y, 0.0) for y in y0])
sim.context.setVelocitiesToTemperature(T * kelvin, args.seed)

nframes = args.nsteps // args.stride
x = np.zeros((nframes, args.nrep), dtype=np.float16)
t = np.zeros(nframes)
for fr in range(nframes):
    sim.step(args.stride)
    st = sim.context.getState(getPositions=True)
    pos = st.getPositions(asNumpy=True).value_in_unit(nanometer)
    x[fr] = pos[:,0]
    t[fr] = (fr + 1) * args.stride * args.dt / 1000.0  # ps

np.savez_compressed(f"{args.out}.npz", x=x, times=t, lam=lam, k=k, omega=args.omega,
                    gamma_x=g_solvent, gamma_y=g_y, dt_fs=args.dt)
print("done")
