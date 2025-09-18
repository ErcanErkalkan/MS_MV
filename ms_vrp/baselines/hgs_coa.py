
import numpy as np
from .common import schedule_from_keys, boundary_lns, keys_from_schedule, local_refine, better, evaluate_schedule
from ms_vrp.heuristics.encoding import random_keys_encode

def run_hgs_coa(instance, seed=0, pop=30, gens=50, weights=None, penalty_shift=1000.0, lns_period=5):
    rng = np.random.default_rng(seed)
    P = [random_keys_encode(instance.n, rng) for _ in range(pop)]
    F = [evaluate_schedule(instance, schedule_from_keys(instance, k), weights, penalty_shift) for k in P]

    for g in range(gens):
        # Hunger Games step: hunger ~ rank
        ranks = np.argsort([ (f['penalty']>0, f['obj']) for f in F ])
        hunger = np.linspace(1.0, 0.1, pop)[np.argsort(ranks)]
        # Chimp (oscillation/attack) coefficients
        A = 2.0*(1 - g/max(1,gens))  # linearly decreasing exploration
        for i in range(pop):
            # pick leaders
            idxs = rng.choice(range(pop), size=3, replace=False)
            L = np.mean([P[j] for j in idxs], axis=0)
            # update with hunger + chimp oscillation
            r1 = rng.random(P[i].shape); r2 = rng.random(P[i].shape)
            D  = np.abs(r2*L - P[i])
            trial = L - A*r1*D
            # hunger pull to the current best
            b_idx = int(np.argmin([ (f['penalty']>0, f['obj']) for f in F ]))
            trial = hunger[i]*trial + (1-hunger[i])*P[b_idx]
            trial = np.mod(trial, 1.0)
            # evaluate
            f = evaluate_schedule(instance, schedule_from_keys(instance, trial), weights, penalty_shift)
            if better(f, F[i]):
                P[i], F[i] = trial, f
        if (g+1) % lns_period == 0:
            P = boundary_lns(instance, P, weights, penalty_shift, frac=0.15, rng=rng)
            for i in rng.choice(range(pop), size=max(1,pop//6), replace=False):
                sch = schedule_from_keys(instance, P[i])
                sch2, f2 = local_refine(instance, sch, weights, penalty_shift, max_iters=30, rng=rng)
                if better(f2, F[i]):
                    P[i] = keys_from_schedule(instance, sch2, P[i]); F[i] = f2
    return min(F, key=lambda x: (x['penalty']>0, x['obj']))
