import numpy as np
from .encoding import random_keys_encode, mutate_keys
from .decoding import decode_keys_to_schedule
from .feasibility import evaluate_schedule

def _is_better(f_new, f_old):
    if f_new["penalty"] == 0 and f_old["penalty"] > 0:
        return True
    if f_new["penalty"] == 0 and f_old["penalty"] == 0:
        return f_new["obj"] <= f_old["obj"]
    if f_new["penalty"] > 0 and f_old["penalty"] > 0:
        return f_new["obj"] <= f_old["obj"]
    return False

def run_de(instance, seed=0, pop=30, gens=50, F=0.8, CR=0.7, weights=None, penalty_shift=1000.0):
    rng = np.random.default_rng(seed)
    keys = [random_keys_encode(instance.n, rng) for _ in range(pop)]
    fits = []
    for k in keys:
        sch = decode_keys_to_schedule(instance, k)
        fits.append(evaluate_schedule(instance, sch, weights, penalty_shift))
    for g in range(gens):
        for i in range(pop):
            idxs = np.random.choice([j for j in range(pop) if j!=i], size=3, replace=False)
            donors = [keys[idxs[0]], keys[idxs[1]], keys[idxs[2]]]
            trial = mutate_keys(keys[i], F, donors, rng)
            if rng.random() < CR:
                sch_t = decode_keys_to_schedule(instance, trial)
                fit_t = evaluate_schedule(instance, sch_t, weights, penalty_shift)
                if _is_better(fit_t, fits[i]):
                    keys[i] = trial
                    fits[i] = fit_t
    best = min(fits, key=lambda x: x['obj'])
    return best
