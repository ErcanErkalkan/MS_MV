import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, rankdata as rd

def friedman_test(table):
    # table: rows = instances, columns = methods (values = scores, lower better)
    return friedmanchisquare(*[table[:,j] for j in range(table.shape[1])])

def holm_bonferroni(p_values):
    # return sorted indices and adjusted pvals
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty_like(p_values, dtype=float)
    for k, i in enumerate(order):
        adj[i] = min(1.0, (m - k) * p_values[i])
    return order, adj

def cliffs_delta(a, b):
    # Returns Cliff's delta effect size for a vs b
    import itertools
    n1, n2 = len(a), len(b)
    more = sum(x>y for x,y in itertools.product(a,b))
    less = sum(x<y for x,y in itertools.product(a,b))
    return (more - less) / (n1*n2)
