
from .common import schedule_from_keys, keys_from_schedule, boundary_lns, local_refine, better, evaluate_schedule
import numpy as np
from ms_vrp.heuristics.encoding import random_keys_encode

def de_mutate(x, donors, F):
    return donors[0] + F*(donors[1]-donors[2])

def ga_crossover(a, b, rng):
    mask = rng.random(a.shape) < 0.5
    return np.where(mask, a, b)

def whale_move(x, best, rng):
    # simplistic encircling/prey model
    A = 2*rng.random(x.shape) - 1.0
    C = 2*rng.random(x.shape)
    D = np.abs(C*best - x)
    return best - A*D

def run_wodega(instance, seed=0, pop=30, gens=50, weights=None, penalty_shift=1000.0, lns_period=5):
    rng = np.random.default_rng(seed)
    P = [random_keys_encode(instance.n, rng) for _ in range(pop)]
    fits = []
    for k in P:
        sch = schedule_from_keys(instance, k)
        fits.append(evaluate_schedule(instance, sch, weights, penalty_shift))
    for g in range(gens):
        # find best
        best_idx = int(np.argmin([ (f['penalty']>0, f['obj']) for f in fits ]))
        best_k, best_f = P[best_idx], fits[best_idx]
        F = 0.6 + 0.3*(1.0 - min(1.0, np.std(np.stack(P))))
        for i in range(pop):
            idx = rng.choice([j for j in range(pop) if j!=i], size=3, replace=False)
            trial_de = np.mod(de_mutate(P[i], [P[idx[0]], P[idx[1]], P[idx[2]]], F), 1.0)
            trial_ga = np.mod(ga_crossover(P[i], P[idx[0]], rng), 1.0)
            trial_wh = np.mod(whale_move(P[i], best_k, rng), 1.0)
            # pick one at random and evaluate
            cand = [trial_de, trial_ga, trial_wh][int(rng.integers(0,3))]
            sch = schedule_from_keys(instance, cand)
            f = evaluate_schedule(instance, sch, weights, penalty_shift)
            if better(f, fits[i]):
                P[i], fits[i] = cand, f
        if (g+1) % lns_period == 0:
            P = boundary_lns(instance, P, weights, penalty_shift, frac=0.15, rng=rng)
            # quick local refine on a few
            for i in rng.choice(range(pop), size=max(1,pop//5), replace=False):
                sch = schedule_from_keys(instance, P[i])
                sch2, f2 = local_refine(instance, sch, weights, penalty_shift, max_iters=40, rng=rng)
                if better(f2, fits[i]):
                    P[i] = keys_from_schedule(instance, sch2, P[i]); fits[i] = f2
    best = min(fits, key=lambda x: (x['penalty']>0, x['obj']))
    return best
