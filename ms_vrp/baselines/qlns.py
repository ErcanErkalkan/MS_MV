
import numpy as np
from .common import schedule_from_keys, keys_from_schedule, boundary_lns, local_refine, better, evaluate_schedule
from ms_vrp.heuristics.encoding import random_keys_encode

ACTIONS = ["relocate", "swap", "two_opt", "lns"]

def discretize_state(instance, sch):
    # rough features: avg route length (km), avg route size, fraction near TW border (approx via route_tw)
    n_routes = max(1, len(sch))
    sizes = [len(seq) for seq in sch.values()]
    avg_size = sum(sizes)/n_routes
    # crude: use distance to depot of last node as proxy
    import math
    last_d = []
    for seq in sch.values():
        if not seq: continue
        last = seq[-1]
        last_d.append(float(instance.D[last][0]))
    avg_last = sum(last_d)/max(1,len(last_d))
    # discretize into bins 0/1/2
    b1 = 0 if avg_size<5 else (1 if avg_size<10 else 2)
    b2 = 0 if avg_last<5 else (1 if avg_last<10 else 2)
    return (b1, b2)

def run_qlns(instance, seed=0, pop=30, gens=50, weights=None, penalty_shift=1000.0, eps=0.2, alpha=0.5, gamma=0.8):
    rng = np.random.default_rng(seed)
    P = [random_keys_encode(instance.n, rng) for _ in range(pop)]
    F = [evaluate_schedule(instance, schedule_from_keys(instance, k), weights, penalty_shift) for k in P]
    Q = {}  # state -> action-values

    def select_action(state):
        if state not in Q:
            Q[state] = np.zeros(len(ACTIONS))
        if rng.random() < eps:
            return int(rng.integers(0, len(ACTIONS)))
        return int(np.argmax(Q[state]))

    for g in range(gens):
        i = int(rng.integers(0, pop))
        sch = schedule_from_keys(instance, P[i])
        s = discretize_state(instance, sch)
        a = select_action(s)
        # apply action
        if ACTIONS[a] == "lns":
            P2 = boundary_lns(instance, [P[i]], weights, penalty_shift, frac=0.15, rng=rng)
            sch2 = schedule_from_keys(instance, P2[0])
        else:
            sch2, _ = local_refine(instance, sch, weights, penalty_shift, max_iters=40, rng=rng)
        f1 = F[i]
        f2 = evaluate_schedule(instance, sch2, weights, penalty_shift)
        # reward: improvement in objective (negative cost)
        r = float(f1["obj"] - f2["obj"])
        s2 = discretize_state(instance, sch2)
        if s not in Q: Q[s] = np.zeros(len(ACTIONS))
        if s2 not in Q: Q[s2] = np.zeros(len(ACTIONS))
        Q[s][a] = (1-alpha)*Q[s][a] + alpha*(r + gamma*np.max(Q[s2]))
        if better(f2, f1):
            P[i] = keys_from_schedule(instance, sch2, P[i]); F[i] = f2

    return min(F, key=lambda x: (x['penalty']>0, x['obj']))
