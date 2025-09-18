def evaluate_schedule(instance, routes, weights, penalty_shift):
    # Very simplified evaluator: sums distance/energy/CO2 and basic TW infeasibility penalties
    from ..sustainability.energy_co2 import arc_energy_co2
    import numpy as np
    e, co2 = arc_energy_co2(instance)
    total_cost = 0.0
    total_energy = 0.0
    total_co2 = 0.0
    penalty = 0.0
    TW_viol = 0
    for (k,s), seq in routes.items():
        if not seq: 
            continue
        dist = 0.0
        time = 8.0
        load = 0.0
        last = 0  # depot
        for cid in seq:
            dist += instance.D[last][cid]
            travel = instance.T[last][cid]
            time = max(time + travel, instance.cust.iloc[cid-1].a/60.0)
            if time > instance.cust.iloc[cid-1].b/60.0:
                TW_viol += 1
                penalty += 10000.0 * (time - instance.cust.iloc[cid-1].b/60.0)
            time += instance.cust.iloc[cid-1].service/60.0
            load += instance.cust.iloc[cid-1].demand
            last = cid
        dist += instance.D[last][0]  # return
        time += instance.T[last][0]
        if time - 8.0 > 1.05*instance.Ts:
            penalty += penalty_shift * (time - 8.0 - 1.05*instance.Ts)
        if load > instance.capacity:
            penalty += 10000.0 * (load - instance.capacity)
        if dist > instance.max_dist:
            penalty += 10000.0 * (dist - instance.max_dist)
        total_cost += dist
        total_energy += (e[0][0] * 0 + dist * (instance.ev_kwh_per_km*instance.ev_ratio))  # approx
        total_co2 += dist * ((1-instance.ev_ratio)*instance.ice_ef/1000.0 + instance.ev_ratio*instance.ev_kwh_per_km*instance.grid_g_per_kwh/1000.0)
    obj = weights['cost']*total_cost + weights['energy']*total_energy + weights['co2']*total_co2 + penalty
    return {
        "obj": obj,
        "cost": total_cost,
        "energy": total_energy,
        "co2": total_co2,
        "penalty": penalty,
        "tw_viol": TW_viol
    }
