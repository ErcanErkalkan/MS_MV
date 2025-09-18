import numpy as np
import pandas as pd
from pulp import LpProblem, LpMinimize, LpVariable, LpBinary, lpSum, LpStatus, PULP_CBC_CMD, LpContinuous, value
from ..sustainability.energy_co2 import arc_energy_co2

def solve_milp(instance, weights, penalty_shift, time_limit_s=60):
    # Small-instance MILP (n <= 20 recommended)
    n = instance.n
    m = instance.m
    S = instance.shifts
    Ts = instance.Ts
    rest = instance.rest_min
    Dmax = instance.max_dist
    Ccap = instance.capacity

    D = instance.D
    T = instance.T
    e, co2 = arc_energy_co2(instance)

    # Indices: nodes 0..n (0 depot), vehicles k=0..m-1, shifts s=0..S-1
    nodes = range(n+1)
    customers = range(1, n+1)
    K = range(m)
    Sh = range(S)

    prob = LpProblem("MSVRPTW_Sustainable", LpMinimize)

    x = LpVariable.dicts("x", (nodes, nodes, K, Sh), 0, 1, LpBinary)
    t = LpVariable.dicts("t", (customers,), 0, None, LpContinuous) # service start
    start = LpVariable.dicts("start", (K, Sh), 0, None, LpContinuous)
    end = LpVariable.dicts("end", (K, Sh), 0, None, LpContinuous)
    a = LpVariable.dicts("active", (K, Sh), 0, 1, LpBinary)
    o = LpVariable.dicts("overflow", (K, Sh), 0, None, LpContinuous)
    u = LpVariable.dicts("u", (customers, K, Sh), 0, n-1, LpContinuous)

    # Objective
    obj = 0
    for i in nodes:
        for j in nodes:
            if i==j: continue
            for k in K:
                for s in Sh:
                    obj += (weights['cost']*D[i][j] + weights['energy']*e[i][j] + weights['co2']*co2[i][j]) * x[i][j][k][s]
    for k in K:
        for s in Sh:
            obj += penalty_shift * o[k][s]
    prob += obj

    # Single visit per customer
    for j in customers:
        prob += lpSum(x[i][j][k][s] for i in nodes if i!=j for k in K for s in Sh) == 1

    # Flow conservation (per k,s)
    for i in customers:
        for k in K:
            for s in Sh:
                prob += lpSum(x[i][j][k][s] for j in nodes if j!=i) - lpSum(x[j][i][k][s] for j in nodes if j!=i) == 0

    # Depot usage ties to active
    for k in K:
        for s in Sh:
            prob += lpSum(x[0][j][k][s] for j in customers) == a[k][s]
            prob += lpSum(x[i][0][k][s] for i in customers) == a[k][s]

    # Capacity per (k,s) (approximate by sum of demands on outgoing arcs)
    dem = instance.cust['demand'].to_numpy()
    for k in K:
        for s in Sh:
            prob += lpSum(dem[j-1] * lpSum(x[i][j][k][s] for i in nodes if i!=j) for j in customers) <= Ccap

    # Max distance per shift
    for k in K:
        for s in Sh:
            prob += lpSum(D[i][j]*x[i][j][k][s] for i in nodes for j in nodes if i!=j) <= Dmax

    # Time windows at customers
    a_j = instance.cust['a'].to_numpy()/60.0
    b_j = instance.cust['b'].to_numpy()/60.0
    s_j = instance.cust['service'].to_numpy()/60.0

    for j in customers:
        prob += t[j] >= a_j[j-1]
        prob += t[j] <= b_j[j-1]

    M = max(1.0, np.max(b_j - a_j + s_j + T.max())) * 10.0

    # Precedence constraints (depot->cust, cust->cust, cust->depot)
    for k in K:
        for s in Sh:
            for j in customers:
                prob += start[k][s] + T[0][j] - M*(1 - x[0][j][k][s]) <= t[j]
            for i in customers:
                for j in customers:
                    if i==j: continue
                    prob += t[i] + s_j[i-1] + T[i][j] - M*(1 - x[i][j][k][s]) <= t[j]
            for i in customers:
                prob += t[i] + s_j[i-1] + T[i][0] - M*(1 - x[i][0][k][s]) <= end[k][s]

    # Shift duration soft (<= 1.05 Ts + o)
    for k in K:
        for s in Sh:
            prob += end[k][s] - start[k][s] <= 1.05*Ts + o[k][s]

    # Rest between consecutive active shifts (approximate; if both active)
    Mrest = 1000.0
    for k in K:
        for s in range(S-1):
            prob += start[k][s+1] - end[k][s] + Mrest*(2 - a[k][s] - a[k][s+1]) >= instance.rest_min

    # Subtour elimination MTZ within (k,s)
    for k in K:
        for s in Sh:
            for i in customers:
                for j in customers:
                    if i==j: continue
                    prob += u[i][k][s] - u[j][k][s] + (n-1)*x[i][j][k][s] <= n-2

    # Solve
    try:
        import gurobipy  # noqa: F401
        solver = None  # Let PuLP use gurobi if available (requires license & env)
    except Exception:
        solver = PULP_CBC_CMD(timeLimit=time_limit_s, msg=False)
    prob.solve(solver)
    status = LpStatus[prob.status]
    # Extract objective and simple metrics
    z = value(prob.objective)
    # Summaries
    return {"status": status, "obj": z}
