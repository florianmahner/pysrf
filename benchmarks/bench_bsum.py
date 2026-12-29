import os
import csv
import sys

from time import perf_counter

import numpy as np

from pysrf._bsum import BACKEND, update_w


def benchmark(n: int, rank: int, sweeps: int) -> None:
    rng = np.random.default_rng(42)
    factors = rng.random((n, rank))
    m = factors @ factors.T
    w = rng.random((n, rank)) * np.sqrt(m.mean() / rank)
    writer = csv.writer(sys.stdout)
    threads = os.environ.get("OPENBLAS_NUM_THREADS", "auto")
    for block_size in (50, 100, 200):
        update_w(m, w, max_iter=1, block_size=block_size)
        start = perf_counter()
        update_w(m, w, max_iter=sweeps, block_size=block_size)
        writer.writerow([n, rank, sweeps, block_size, threads, perf_counter() - start])
        sys.stdout.flush()


if __name__ == "__main__":
    if BACKEND != "cython":
        raise RuntimeError("Compile the PySRF extension before benchmarking")
    print("n,rank,max_iter,block_size,threads,total_s")
    for size in (5000, 10000, 20000):
        benchmark(size, rank=50, sweeps=5)
