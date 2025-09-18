import numpy as np
import random

class RNG:
    def __init__(self, seed: int):
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

    def rand(self):
        return random.random()
