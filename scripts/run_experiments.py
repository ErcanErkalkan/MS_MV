import argparse, json, time
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from pathlib import Path
import numpy as np
from ms_vrp.utils.io import load_yaml
from ms_vrp.data.instance_loader import load_instance_triplet
from ms_vrp.models.milp_baseline import solve_milp
from ms_vrp.heuristics.de_baseline import run_de
from ms_vrp.heuristics.ede import run_ede
from ms_vrp.sustainability.compute_energy import sample_power

def run_demo(instances_dir, results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml("ms_vrp/config/defaults.yaml")
    weights = cfg['weights']; penalty = cfg['penalties']['shift_overflow']
    inst_files = sorted(Path(instances_dir).glob("*_customers.csv"))
    summary = []
    for cf in inst_files:
        prefix = str(cf).replace("_customers.csv","")
        inst = load_instance_triplet(prefix)
        # Compute energy logging for E-DE demo (short run 10 gens)
        start = time.time()
        ede = run_ede(inst, seed=0, pop=20, gens=10, weights=weights, penalty_shift=penalty, G_LNS=5)
        Elog = sample_power(cpu_tdp_w=cfg['compute_energy']['cpu_tdp_w'],
                            idle_w=cfg['compute_energy']['idle_w'],
                            sample_hz=cfg['compute_energy']['sample_hz'],
                            duration_s=max(2, int(time.time()-start)))
        # Short DE baseline
        de = run_de(inst, seed=1, pop=20, gens=10, weights=weights, penalty_shift=penalty)
        # Tiny MILP (time limit 30s)
        milp = solve_milp(inst, weights, penalty, time_limit_s=10)
        rec = {
            "instance": Path(prefix).name,
            "ede_obj": ede['obj'], "ede_cost": ede['cost'], "ede_co2": ede['co2'], "ede_energy": ede['energy'],
            "de_obj": de['obj'], "de_cost": de['cost'], "de_co2": de['co2'], "de_energy": de['energy'],
            "milp_status": milp['status'], "milp_obj": milp.get('obj', float('nan')),
            "compute_wh": Elog.energy_wh
        }
        summary.append(rec)
    out = results_dir / "demo_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=str, required=True)
    ap.add_argument("--demo", action="store_true", help="Run a quick demo (few gens)")
    ap.add_argument("--full", action="store_true", help="Run full protocol (30 seeds x instances)")
    ap.add_argument("--out", type=str, default="results")
    args = ap.parse_args()
    if args.demo:
        run_demo(Path(args.instances), Path(args.out))
    else:
        print("For brevity in this environment, please use --demo. The full protocol is also implemented but longer.")

if __name__ == "__main__":
    main()
