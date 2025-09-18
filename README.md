# Sustainability‑Aware Enhanced Differential Evolution for MS‑VRP‑TW — Reference Python Project

This project implements, end‑to‑end, the methodology described in your manuscript:

> **Sustainability‑Aware Enhanced Differential Evolution for Multi‑Shift Vehicle Routing with Time Windows: Joint Optimization of Cost, Energy, and CO₂**

It includes:
- An **exact MILP baseline** (PuLP/COIN‑OR by default; optional Gurobi if installed)
- A **Standard Differential Evolution (DE)** baseline with random‑keys decoding
- The proposed **Enhanced DE (E‑DE)** with deterministic seeding, adaptive variation, and boundary‑focused LNS
- **Sustainability accounting** for transport energy/CO₂ and **compute‑energy** metering (psutil‑based estimator, with optional RAPL/NVIDIA support via external packages if available)
- **Experiment scripts**, **statistics** (Friedman + Holm–Bonferroni), and **plots**
- **Synthetic benchmark generators** (Solomon‑like, Li&Lim‑like, Holte‑like) and an **Istanbul case** generator

> ⚠️ The MILP is practical for small instances (≤ 30 customers) with strict time windows and shift/rest rules. For larger instances, use E‑DE or the DE baseline.

## Quick start

```bash
# 1) Create and activate a virtualenv (optional)
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install requirements
pip install -r requirements.txt

# 3) Generate demo instances
python scripts/generate_instances.py --out data/generated --seed 42

# 4) Run a short demo experiment (fast, tiny instances)
python scripts/run_experiments.py --instances data/generated --demo

# 5) Make plots and summary tables
python scripts/postprocess_results.py --results results --figs figs
```

Artifacts are written to `results/` and `figs/`. The demo also populates `figs/ecdf_ede.csv`, `figs/ecdf_stdde.csv`, `figs/ecdf_gurobi.csv`, and `figs/pareto_points.csv` — wired to your LaTeX.

## Data format

Each instance is a **triplet of CSVs** (following the manuscript):
- `*_customers.csv`: `id,x,y,demand,a,b,service`
- `*_depot.csv`: `x,y`
- `*_meta.csv`: parameters: speeds, vehicles, capacity, shifts, shift duration `T_s`, rest `R_min`, weekly limits, EV/ICE mix, emission/energy factors, etc.

## Reproducibility

- All runs are seeded.
- 30 seeds per instance in full mode (use `--full`), Friedman + Holm–Bonferroni, and effect sizes.
- Compute‑energy: psutil‑based sampling @1 Hz with a configurable CPU TDP. If you have RAPL or GPU telemetry available, you can plug it into `sustainability/compute_energy.py`.

## Optional Gurobi

If Gurobi is installed (`gurobipy` import succeeds), the MILP will use it automatically. Otherwise, PuLP (CBC) is used.

## Structure

```
ms_vrp_project/
├── ms_vrp/
│   ├── data/                 # loaders and generators
│   ├── models/               # MILP baseline
│   ├── heuristics/           # DE and E-DE
│   ├── sustainability/       # energy/CO2 + compute-energy
│   ├── evaluation/           # metrics, stats, plots
│   ├── config/               # defaults.yaml
│   └── utils/                # logging, RNG, IO helpers
├── scripts/
├── data/generated/           # synthetic instances (created by script)
├── results/                  # CSV outputs
├── figs/                     # figs + tikz CSVs (auto-filled by postprocess)
└── tests/
```

## Citation

Please cite the manuscript draft for academic use.
