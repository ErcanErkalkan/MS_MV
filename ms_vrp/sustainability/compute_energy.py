import time
import psutil
from dataclasses import dataclass

@dataclass
class EnergyLog:
    timestamps: list
    power_w: list
    energy_wh: float

def sample_power(cpu_tdp_w=65.0, idle_w=12.0, sample_hz=1, duration_s=None, stop_flag=None):
    # Simple estimator: P = idle + (TDP-idle) * (cpu_util/100)
    dt = 1.0 / max(1, sample_hz)
    timestamps, power = [], []
    start = time.time()
    last = start
    while True:
        now = time.time()
        if duration_s is not None and (now - start) >= duration_s:
            break
        if stop_flag is not None and stop_flag():
            break
        util = psutil.cpu_percent(interval=None)  # non-blocking; we sleep dt after
        P = idle_w + (cpu_tdp_w - idle_w) * (util/100.0)
        timestamps.append(now)
        power.append(P)
        time.sleep(dt)
    # Trapezoidal integration
    energy_wh = 0.0
    for i in range(1, len(timestamps)):
        dt_h = (timestamps[i] - timestamps[i-1]) / 3600.0
        energy_wh += 0.5 * (power[i] + power[i-1]) * dt_h
    return EnergyLog(timestamps, power, energy_wh)
