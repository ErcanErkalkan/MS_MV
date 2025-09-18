from ms_vrp.data.generators import write_instance_triplet
from ms_vrp.data.instance_loader import load_instance_triplet
from ms_vrp.heuristics.de_baseline import run_de
from ms_vrp.heuristics.ede import run_ede

def test_pipeline(tmp_path):
    pref = write_instance_triplet(tmp_path, "tiny", n_customers=12, seed=0)
    inst = load_instance_triplet(pref)
    w = {"cost":1.0,"energy":1.0,"co2":1.0}
    de = run_de(inst, seed=1, pop=10, gens=5, weights=w, penalty_shift=1000.0)
    ed = run_ede(inst, seed=1, pop=10, gens=5, weights=w, penalty_shift=1000.0)
    assert de['obj'] > 0.0 and ed['obj'] > 0.0
