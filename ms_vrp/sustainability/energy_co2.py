import numpy as np

def arc_energy_co2(instance):
    # Returns e_ij (kWh) and co2_ij (kg) matrices for arcs including depot (0)
    D = instance.D  # km
    n = D.shape[0]-1
    # Mix ICE and EV by ratio for fleet average intensity factors
    ev_kwh_per_km = instance.ev_kwh_per_km
    ice_ef = instance.ice_ef / 1000.0  # kg/km
    grid_ef = instance.grid_g_per_kwh / 1000.0  # kg/kWh
    ev_ratio = instance.ev_ratio
    # Average energy and CO2 per km for the mixed fleet
    avg_kwh_per_km = ev_ratio * ev_kwh_per_km
    avg_co2_per_km = (1-ev_ratio) * ice_ef + ev_ratio * ev_kwh_per_km * grid_ef
    e = avg_kwh_per_km * D
    co2 = avg_co2_per_km * D
    return e, co2
