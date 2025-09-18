import numpy as np
import pandas as pd
from pathlib import Path

def _gen_customers(n, area_km=20, demand_lo=1, demand_hi=10, tw_width=(60, 120), seed=0):
    rng = np.random.default_rng(seed)
    # Coordinates in km, later converted to (x,y) arbitrary units
    x = rng.uniform(0, area_km, n)
    y = rng.uniform(0, area_km, n)
    demand = rng.integers(demand_lo, demand_hi+1, n)
    # Two-band windows (morning, afternoon)
    bands = rng.choice([0,1], size=n)
    start = np.where(bands==0, rng.normal(9*60, 45, n), rng.normal(14*60, 45, n))
    width = rng.integers(tw_width[0], tw_width[1]+1, n)
    a = np.clip(start - width//2, 8*60, 18*60-60)  # earliest
    b = np.clip(a + width, a+30, 18*60) # latest
    service = np.clip(rng.normal(10, 3, n), 5, 20)
    df = pd.DataFrame({
        "id": range(1, n+1),
        "x": x, "y": y,
        "demand": demand,
        "a": a.round(1),
        "b": b.round(1),
        "service": service.round(1)
    })
    return df

def _gen_depot(area_km=20):
    return pd.DataFrame([{"x": area_km/2, "y": area_km/2}])

def _gen_meta(vehicles=6, capacity=200, Ts_min=480, shifts=2, max_dist_km=220,
              rest_min_h=11, weekly_limit_h=40, avg_speed_kmh=25, ev_ratio=0.3,
              ice_ef=180, ev_kwh_per_km=0.22, grid_g_per_kwh=430):
    return pd.DataFrame([{
        "vehicles": vehicles, "capacity": capacity,
        "shifts": shifts, "Ts_min": Ts_min, "max_distance_km": max_dist_km,
        "rest_min_h": rest_min_h, "weekly_limit_h": weekly_limit_h,
        "avg_speed_kmh": avg_speed_kmh,
        "ev_ratio": ev_ratio,
        "ice_ef_g_per_km": ice_ef,
        "ev_kwh_per_km": ev_kwh_per_km,
        "grid_g_per_kwh": grid_g_per_kwh
    }])

def write_instance_triplet(base_path: str, name: str, n_customers: int, seed: int=0):
    path = Path(base_path); path.mkdir(parents=True, exist_ok=True)
    customers = _gen_customers(n_customers, seed=seed)
    depot = _gen_depot()
    meta = _gen_meta(vehicles=max(4, n_customers//20), capacity=200,
                     Ts_min=480 if n_customers<=120 else 600,
                     shifts=2, max_dist_km=220 if n_customers<=120 else 260)
    customers.to_csv(path / f"{name}_customers.csv", index=False)
    depot.to_csv(path / f"{name}_depot.csv", index=False)
    meta.to_csv(path / f"{name}_meta.csv", index=False)
    return str(path / f"{name}")

