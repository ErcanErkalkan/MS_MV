
import numpy as np
from .common import schedule_from_keys, keys_from_schedule, local_refine, boundary_lns, better, evaluate_schedule
from ms_vrp.heuristics.encoding import random_keys_encode

def levy_like(rng, shape):
    u = rng.normal(0, 1, shape)
    v = rng.normal(0, 1, shape)
    return u / (np.abs(v) + 1e-9)

def run_osprey(instance, seed=0, pop=30, gens=50, weights=None, penalty_shift=1000.0, lns_period=5):
    rng = np.random.default_rng(seed)
    P = [random_keys_encode(instance.n, rng) for _ in range(pop)]
    F = [evaluate_schedule(instance, schedule_from_keys(instance, k), weights, penalty_shift) for k in P]

    for g in range(gens):
        best_idx = int(np.argmin([ (f['penalty']>0, f['obj']) for f in F ]))
        best = P[best_idx]
        for i in range(pop):
            step = levy_like(rng, P[i].shape) * (0.1 + 0.1*rng.random())
            trial = np.mod(P[i] + step*(best - P[i]) + 0.05*rng.random(P[i].shape), 1.0)
            f = evaluate_schedule(instance, schedule_from_keys(instance, trial), weights, penalty_shift)
            if better(f, F[i]):
                P[i], F[i] = trial, f
        if (g+1) % lns_period == 0:
            P = boundary_lns(instance, P, weights, penalty_shift, frac=0.15, rng=rng)
            for i in rng.choice(range(pop), size=max(1,pop//5), replace=False):
                sch = schedule_from_keys(instance, P[i])
                sch2, f2 = local_refine(instance, sch, weights, penalty_shift, max_iters=30, rng=rng)
                if better(f2, F[i]):
                    P[i] = keys_from_schedule(instance, sch2, P[i]); F[i] = f2
    return min(F, key=lambda x: (x['penalty']>0, x['obj']))
