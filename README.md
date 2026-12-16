# Landscape roughness, memory and the viscosity dependence of barrier crossing

Simulation and analysis code for the manuscript studying whether roughness of a free-energy
landscape explains fractional viscosity dependence of barrier-crossing times,
τ ∝ (η/η₀)^α with α < 1.

The systems are a particle crossing a double well with:

- **1D cosine roughness**, implicit (Langevin) solvent
- **1D Gaussian-random-field (GRF) roughness**, implicit solvent
- **a 2D hidden-coordinate model**, where coupling x to a harmonic coordinate y produces both a
  rough potential of mean force along x and a memory kernel
- **explicit TIP3P water**, compared with matched implicit-solvent runs

All simulations use [OpenMM](https://openmm.org). Mean first-passage times (MFPTs) are
estimated with a censoring correction (Kaplan–Meier / exponential maximum likelihood), and α is
fitted to τ against η/η₀.

## Repository layout

```
sims_1d/
  cosine/   simulate.py               1D cosine double well (Langevin)
            run_eps_sweep.sh          ε sweep at ω = 20                          Fig 3a
            run_omega_sweep.sh        ω sweep at ε = 1                           Fig 3b
            run_2d_pmf_control.sh     1D −ε cos control matching the 2D PMF      2D decomposition
  grf/      simulate.py               1D GRF double well (Langevin)
            run_eps_sweep.sh          ε sweep, one landscape seed per run        Fig 3c, 3e
            run_omega_sweep.sh        ω (mean frequency) sweep, seed 115         Fig 3d
sims_2d/    simulate_2d.py            2D hidden-coordinate model (BAOAB, per-axis friction)
            run_eps_sweep.sh          ε sweep at ω = 10, one y friction per run  Fig 5a, 5c
            simulate_2d_TS_frozen.py  x frozen at the PMF maximum, force on x saved
            run_kernel_TS_frozen.sh   memory-kernel runs, one per ε              Fig 5b
sims_tip3p/ simulate_tip3p.py         cosine double well, LJ particle in TIP3P   Fig 4b
            simulate_tip3p_grf.py     GRF double well, LJ particle in TIP3P      Fig 4
            simulate_implicit.py      matched Langevin runs, cosine              Fig 4b
            simulate_implicit_grf.py  matched Langevin runs, GRF                 Fig 4
            simulate_tip3p_kernel.py  particle restrained at the barrier top     Fig 4a
            run_*.sh                  batch scripts for each of the above
analysis/
  mfpt/     mfpt_censored_1d.ipynb    censored MFPTs and α, 1D cosine and GRF (ε and ω sweeps)
            mfpt_censored_2d.ipynb    censored MFPTs and α, 2D model
            mfpt_censored_tip3p.ipynb censored MFPTs and α, TIP3P vs implicit, rugged vs smooth
```

## Requirements

- **Simulations:** Python 3 with OpenMM and NumPy. A CUDA GPU is strongly recommended; the
  batch scripts were run one GPU per job.
- **Analysis notebooks:** Python ≥ 3.7 with NumPy, SciPy, Matplotlib, pandas, scikit-learn,
  tqdm and Jupyter.

## Running

Every batch script runs from the folder where the output should go and finds its Python script
next to itself, so it can be launched from anywhere:

```bash
mkdir -p runs/cosine_eps && cd runs/cosine_eps
bash /path/to/sims_1d/cosine/run_eps_sweep.sh                       # or: sbatch ...
PYTHON="conda run -n openmm python3" bash /path/to/sims_1d/cosine/run_eps_sweep.sh
```

Each script carries an example SLURM header; edit it for your cluster. Each run writes
`trajectory.npz` (and `simulation.log`) into its own `eta_<η>/` folder. Run the analysis
notebook for that system from the top output folder; it writes one `mfpt_censored_vs_eta.dat`
per series.

Where a series was produced by changing one setting at the top of a batch script (landscape seed,
y friction, water mass scale, timestep), the script's header comment lists every value used in
the paper.

## Conventions and parameters

**Units** are OpenMM's: nm, ps, kJ/mol, amu. T = 300 K, particle mass 12 amu.

**Double well:** V(x) = V₀/b⁴ · ((x − a/2)² − b²)², with V₀ = 9 kJ/mol and b = 0.25 nm.
- 1D and 2D: a = 1 nm, wells at 0.25 and 0.75 nm; MFPT cores x < 0.25 and x > 0.75 nm.
- TIP3P and matched implicit runs: a = 3 nm (3 nm water box), wells at 1.25 and 1.75 nm.

**Viscosity:** η/η₀ ∈ {1, 1.4, 2, 2.5, 3, 4, 5, 6, 8, 10} for Langevin runs,
friction γ = γ₀ · η/η₀ with γ₀ = 50 ps⁻¹ (25 ps⁻¹ for the implicit runs matched to TIP3P).
In TIP3P, η/η₀ ∈ {1, 1.4, 2, 2.5} is set by scaling every water oxygen mass by (η/η₀)²,
with the timestep dt = η/η₀ fs.

**Roughness amplitude ε:**
- 1D cosine, GRF and TIP3P runs: `-scale_epsilon` in units of 2.5 kJ/mol (≈ 1 k_BT at 300 K).
- 2D model: `--eps` in units of k_BT = 2.494 kJ/mol, with ε = λ²/4k (coupling λ set from ε).

**Cosine roughness:** ε · cos(ω (x − a/2)/b).

**GRF roughness:** ε √(2/M) Σⱼ cos(Kⱼ (x − a/2)/b + Θⱼ), M = 100, Θⱼ ~ U(0, 2π).
`sims_1d/grf/simulate.py` draws Kⱼ = k̄ (1 + c zⱼ), zⱼ ~ N(0, 1); changing k̄ squeezes one
landscape shape in x (frequency sweep). With k̄ = 20 and c = 0.5 this is identical to Kⱼ ~ N(20, 10),
which the TIP3P and implicit GRF scripts use. Seed 115 is the landscape shown throughout;
the seed spread in Fig 3e also uses seeds 568, 2684, 3256, 6554, 6609, 7221, 8465, 9327, 9435.

**2D model:** U(x, y) = V_dw(x) + ½ k y² − λ y cos(ω (x − a/2)/b), k = 80 kJ/mol/nm², ω = 10.
Integrating out y gives the PMF F(x) = V_dw(x) − ε(1 + cos(2ω (x − a/2)/b)). The y friction is
viscosity independent (`--scale_y_friction 0`, `--gamma_int` = γ_y); the main results use γ_y = 0,
and γ_y = 2, 5, 10, 20, 50 and 100 ps⁻¹ are the other series. The 1D control
(`sims_1d/cosine/run_2d_pmf_control.sh`) uses −ε cos(20 (x − a/2)/b), the same PMF without y.

**Run lengths** (1000 replicas per Langevin run, frames every 1000 steps):

| System | dt | Steps | Length |
|---|---|---|---|
| 1D cosine and GRF, ε ≤ 2 | 1 fs | 50 M | 50 ns |
| 1D cosine and GRF, ε = 2.5 and 3 | 1 fs | 300 M | 300 ns |
| 1D ω sweeps | 1 fs | 50 M | 50 ns |
| 2D, ε ≤ 2 | 2 fs | 50 M | 100 ns |
| 2D, ε = 2.5 and 3 | 2 fs | 150 M | 300 ns |
| 2D memory kernel (x frozen) | 0.5 fs | 100 k | 50 ps, force saved every 10 fs |
| TIP3P (100 trajectories per η) | η/η₀ fs | 50 M | 50–125 ns |
| Implicit, matched to TIP3P | 1 fs | 50 M | 50 ns |
| TIP3P memory kernel (20 trajectories) | 0.2 fs | 20 k | 4 ps, every step saved |

**Random seeds:** the Langevin scripts accept `-seed` / `--seed` (default 0 = random). The
production runs used random seeds, so a rerun reproduces the results statistically, not bit for
bit. Pass a fixed seed for bit-reproducible trajectories.

## Data

Raw trajectories are not included because of their size. The notebooks regenerate every
`mfpt_censored_vs_eta.dat` and α value from the simulation outputs.

## Still to be added

Analysis for the memory kernels (Figs 4a, 5b), the effective diffusion coefficients (Fig 2),
and the notebook that draws the paper's figures.
