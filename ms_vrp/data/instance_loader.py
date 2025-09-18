import pandas as pd
import numpy as np
from pathlib import Path

class Instance:
    def __init__(self, cust_df, depot_df, meta_df):
        self.cust = cust_df.copy()
        self.depot = depot_df.copy()
        self.meta = meta_df.copy()
        self.n = len(self.cust)
        self.m = int(self.meta.iloc[0]['vehicles'])
        self.capacity = float(self.meta.iloc[0]['capacity'])
        self.Ts = float(self.meta.iloc[0]['Ts_min'])/60.0  # convert to hours
        self.max_dist = float(self.meta.iloc[0]['max_distance_km'])
        self.shifts = int(self.meta.iloc[0]['shifts'])
        self.rest_min = float(self.meta.iloc[0]['rest_min_h'])
        self.weekly_limit_h = float(self.meta.iloc[0]['weekly_limit_h'])
        self.avg_speed = float(self.meta.iloc[0]['avg_speed_kmh'])
        self.ev_ratio = float(self.meta.iloc[0]['ev_ratio'])
        self.ice_ef = float(self.meta.iloc[0]['ice_ef_g_per_km'])
        self.ev_kwh_per_km = float(self.meta.iloc[0]['ev_kwh_per_km'])
        self.grid_g_per_kwh = float(self.meta.iloc[0]['grid_g_per_kwh'])

        # Precompute distance and time matrices (Euclidean + avg_speed)
        coords = np.vstack([[self.depot.iloc[0].x, self.depot.iloc[0].y],
                            self.cust[['x','y']].to_numpy()])
        self.D = np.linalg.norm(coords[:,None,:]-coords[None,:,:], axis=2)  # km
        self.T = self.D / max(1e-6, self.avg_speed)  # hours

def load_instance_triplet(prefix: str) -> Instance:
    base = Path(prefix)
    if base.is_dir():
        # Try to infer name
        # Find *customers.csv
        cands = list(base.glob("*_customers.csv"))
        if not cands:
            raise FileNotFoundError("No *_customers.csv found in directory")
        prefix = str(cands[0]).replace("_customers.csv","")
    cust = pd.read_csv(f"{prefix}_customers.csv")
    depot = pd.read_csv(f"{prefix}_depot.csv")
    meta = pd.read_csv(f"{prefix}_meta.csv")
    return Instance(cust, depot, meta)
