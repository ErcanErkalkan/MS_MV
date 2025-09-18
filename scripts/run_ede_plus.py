import os, json, argparse
from pathlib import Path
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from pathlib import Path
from ms_vrp.data.instance_loader import load_instance_triplet
from ms_vrp.heuristics.ede_plus import run_ede_plus

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--instances", type=str, required=True)
    p.add_argument("--out", type=str, default="results")
    p.add_argument("--pop", type=int, default=40)
    p.add_argument("--gens", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--penalty_shift", type=float, default=1500.0)
    args = p.parse_args()

    inst_dir = Path(args.instances)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    cust_files = sorted(inst_dir.glob("*_customers.csv"))
    triplets = [cf.name[:-len("_customers.csv")] for cf in cust_files]

    rows = []
    for name in triplets:
        prefix = inst_dir / name
        inst = load_instance_triplet(prefix)
        weights = {"cost":1.0, "energy":1.0, "co2":1.0}
        res = run_ede_plus(inst, seed=args.seed, pop=args.pop, gens=args.gens,
                           weights=weights, penalty_shift=args.penalty_shift, G_LNS=5)
        res["algo"]="ede_plus"; res["instance"]=name
        rows.append(res)
        print(f"[{name}] E-DE+: obj={res['obj']:.3f}, cost={res['cost']:.3f}, co2={res['co2']:.3f}, pen={res['penalty']:.3f}")

    (out_dir/"ede_plus_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved -> {out_dir/'ede_plus_results.json'}")

if __name__ == "__main__":
    main()
