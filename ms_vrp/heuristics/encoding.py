import numpy as np

def random_keys_encode(n_customers, rng):
    # Two keys per customer: order key and shift preference key in [0,1)
    keys = rng.random((n_customers, 2))
    return keys

def mutate_keys(keys, F, donors, rng):
    v = donors[0] + F * (donors[1] - donors[2])
    # Blend with current keys
    trial = np.where(rng.random(keys.shape) < 0.5, v, keys)
    # Keep within [0,1)
    trial = np.mod(trial, 1.0)
    return trial
