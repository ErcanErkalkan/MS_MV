import argparse
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ms_vrp.data.generators import write_instance_triplet

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    # Generate tiny demo instances
    write_instance_triplet(args.out, "solomon_100_demo", n_customers=30, seed=args.seed)
    write_instance_triplet(args.out, "li_lim_150_demo", n_customers=36, seed=args.seed+1)
    write_instance_triplet(args.out, "holte_200_demo", n_customers=40, seed=args.seed+2)
    write_instance_triplet(args.out, "istanbul_s_demo", n_customers=32, seed=args.seed+3)
    print("Instances generated under", args.out)

if __name__ == "__main__":
    main()
