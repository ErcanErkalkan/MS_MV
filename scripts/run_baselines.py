
import os, sys, json, argparse
from pathlib import Path

# add project root
sys.path.append(str(Path(__file__).resolve().parents[1]))

from ms_vrp.data.instance_loader import load_instance_triplet
from ms_vrp.baselines.wodega import run_wodega
from ms_vrp.baselines.hgs_coa import run_hgs_coa
from ms_vrp.baselines.antnet_svm import run_antnet_svm
from ms_vrp.baselines.qlns import run_qlns
from ms_vrp.baselines.osprey import run_osprey

ALGOS = {
    "wodega": run_wodega,
    "hgs_coa": run_hgs_coa,
    "antnet_svm": run_antnet_svm,
    "qlns": run_qlns,
    "osprey": run_osprey,
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--instances", type=str, required=True, help="Folder with *_customers.csv triplets")
    p.add_argument("--out", type=str, default="results")
    p.add_argument("--algos", type=str, default="wodega,hgs_coa,antnet_svm,qlns,osprey")
    p.add_argument("--pop", type=int, default=25)
    p.add_argument("--gens", type=int, default=20)
    p.add_argument("--penalty_shift", type=float, default=1500.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    inst_dir = Path(args.instances)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    cust_files = sorted(inst_dir.glob("*_customers.csv"))
    triplets = [cf.name[:-len("_customers.csv")] for cf in cust_files]

    results = []
    for name in triplets:
        prefix = inst_dir / name
        inst = load_instance_triplet(prefix)
        weights = {"cost":1.0,"energy":1.0,"co2":1.0}
        for algo_name in args.algos.split(","):
            run = ALGOS[algo_name]
            res = run(inst, seed=args.seed, pop=args.pop, gens=args.gens,
                      weights=weights, penalty_shift=args.penalty_shift)
            res["algo"] = algo_name; res["instance"] = name
            results.append(res)
            print(f"[{name}] {algo_name}: obj={res['obj']:.3f}, cost={res['cost']:.3f}, co2={res['co2']:.3f}")
    (out_dir / "baselines_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved to {out_dir/'baselines_results.json'}")

if __name__ == "__main__":
    main()
