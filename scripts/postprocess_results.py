import argparse, json
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from pathlib import Path
import numpy as np
import pandas as pd
from ms_vrp.evaluation.plots import write_ecdf_csv, scatter_cost_co2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=str, required=True)
    ap.add_argument("--figs", type=str, required=True)
    args = ap.parse_args()
    res = Path(args.results) / "demo_summary.json"
    if not res.exists():
        print("No demo_summary.json found; run run_experiments.py --demo first.")
        return
    data = json.loads(res.read_text(encoding="utf-8"))
    # Build columns for ECDFs (composite obj)
    ede = np.array([d['ede_obj'] for d in data])
    de  = np.array([d['de_obj']  for d in data])
    milp = np.array([d['milp_obj'] for d in data if d['milp_status']!='Infeasible'])
    Path(args.figs).mkdir(parents=True, exist_ok=True)
    write_ecdf_csv(ede, str(Path(args.figs) / "ecdf_ede.csv"))
    write_ecdf_csv(de, str(Path(args.figs) / "ecdf_stdde.csv"))
    if len(milp)>0:
        write_ecdf_csv(milp, str(Path(args.figs) / "ecdf_gurobi.csv"))
    else:
        # create a minimal MILP ECDF file with placeholder
        write_ecdf_csv(np.array([0.0, 1.0]), str(Path(args.figs) / "ecdf_gurobi.csv"))
    # Pareto points (use ede costs and co2)
    cost = np.array([d['ede_cost'] for d in data])
    co2  = np.array([d['ede_co2'] for d in data])
    scatter_cost_co2(cost, co2, str(Path(args.figs) / "pareto_points.csv"))
    print("Wrote ECDF and Pareto CSVs under", args.figs)

if __name__ == "__main__":
    main()
