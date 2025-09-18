import numpy as np
from copy import deepcopy

# ---- Projenin decoder'ı
from ms_vrp.heuristics.decoding import decode_keys_to_schedule
from ms_vrp.heuristics.feasibility import evaluate_schedule


def schedule_from_keys(instance, keys):
    return decode_keys_to_schedule(instance, keys)

def keys_from_schedule(instance, sch, base_keys):
    order = []
    for _, seq in sch.items():
        order.extend(seq)
    new_keys = base_keys.copy()
    if order:
        step = 1.0/len(order)
        for pos, cid in enumerate(order):
            new_keys[cid-1,0] = (pos*step) % 1.0
    return new_keys

def better(f_new, f_old):
    if f_new["penalty"] == 0 and f_old["penalty"] > 0: return True
    if f_new["penalty"] == 0 and f_old["penalty"] == 0: return f_new["obj"] <= f_old["obj"]
    if f_new["penalty"] > 0 and f_old["penalty"] > 0:  return f_new["obj"] <= f_old["obj"]
    return False

def route_tw_violation(instance, seq):
    if not seq: return 0.0
    t=8.0; last=0; viol=0.0
    for cid in seq:
        row = instance.cust.iloc[cid-1]
        a = float(row.a)/60.0
        b = float(row.b)/60.0
        srv = float(row.service)/60.0
        t = max(t + float(instance.T[last][cid]), a)
        if t > b: viol += (t-b)
        t += srv
        last = cid
    return viol

def best_insertion(instance, sch, cid):
    D = instance.D
    best = None
    for ks, seq in sch.items():
        base = route_tw_violation(instance, seq)
        for pos in range(len(seq)+1):
            prev = 0 if pos==0 else seq[pos-1]
            nxt  = 0 if pos==len(seq) else seq[pos]
            dd   = float(D[prev][cid]) + float(D[cid][nxt]) - float(D[prev][nxt])
            seq2 = seq[:pos] + [cid] + seq[pos:]
            twd  = max(0.0, route_tw_violation(instance, seq2) - base)
            score = 1000.0*twd + dd
            if best is None or score < best[0]:
                best = (score, ks, pos)
    if best is None:
        ks = list(sch.keys())[0]
        sch[ks].append(cid)
    else:
        _, ks, pos = best
        sch[ks].insert(pos, cid)

def boundary_lns(instance, keys_pop, weights, penalty_shift, frac=0.15, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    out = []
    for i in range(len(keys_pop)):
        sch = schedule_from_keys(instance, keys_pop[i])
        for ks, seq in list(sch.items()):
            if len(seq) <= 2: continue
            r = max(1, int(frac*len(seq)))
            removed = seq[-r:]
            sch[ks] = seq[:-r]
            for cid in removed:
                best_insertion(instance, sch, cid)
        out_keys = keys_from_schedule(instance, sch, keys_pop[i])
        out.append(out_keys)
    return out

def local_refine(instance, sch, weights, penalty_shift, max_iters=50, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    def evalS(s): return evaluate_schedule(instance, s, weights, penalty_shift)
    best_s = deepcopy(sch)
    best_f = evalS(best_s)
    for _ in range(max_iters):
        improved = False
        keys = list(best_s.keys())
        ks = keys[int(rng.integers(0, len(keys)))]
        seq = best_s[ks][:]
        if len(seq) < 2:
            continue
        op = int(rng.integers(0,3))
        cand_s = deepcopy(best_s)
        if op == 0:
            i = int(rng.integers(0, len(seq))); j = int(rng.integers(0, len(seq)))
            if i != j:
                x = cand_s[ks].pop(i); cand_s[ks].insert(j, x)
        elif op == 1:
            i = int(rng.integers(0, len(seq))); j = int(rng.integers(0, len(seq)))
            cand_s[ks][i], cand_s[ks][j] = cand_s[ks][j], cand_s[ks][i]
        else:
            i = int(rng.integers(0, len(seq))); j = int(rng.integers(0, len(seq)))
            if i>j: i,j = j,i
            cand_s[ks] = cand_s[ks][:i] + list(reversed(cand_s[ks][i:j+1])) + cand_s[ks][j+1:]
        f = evalS(cand_s)
        if better(f, best_f):
            best_s, best_f = cand_s, f
            improved = True
        if not improved:
            ks2 = keys[int(rng.integers(0, len(keys)))]
            if best_s[ks] and ks2 != ks:
                pos = int(rng.integers(0, len(best_s[ks])))
                cid = best_s[ks].pop(pos)
                insert_pos = int(rng.integers(0, len(best_s[ks2])+1))
                best_s[ks2].insert(insert_pos, cid)
                f2 = evalS(best_s)
                if not better(f2, best_f):
                    best_s[ks2].pop(insert_pos)
                    best_s[ks].insert(pos, cid)
                else:
                    best_f = f2
    return best_s, best_f
