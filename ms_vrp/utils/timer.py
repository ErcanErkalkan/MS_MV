import time
from contextlib import contextmanager

@contextmanager
def stopwatch():
    t0 = time.time()
    yield
    t1 = time.time()
    print(f"Elapsed: {t1 - t0:.2f}s")
