import pandas as pd
import matplotlib.pyplot as plt
from .metrics import ecdf

def write_ecdf_csv(values, out_csv):
    x, y = ecdf(values)
    pd.DataFrame({'obj': x, 'ecdf': y}).to_csv(out_csv, index=False)

def scatter_cost_co2(cost, co2, out_csv):
    pd.DataFrame({'cost': cost, 'co2': co2}).to_csv(out_csv, index=False)
