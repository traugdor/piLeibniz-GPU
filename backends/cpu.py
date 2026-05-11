import multiprocessing
import os

import numpy as np

from utils.progress import ProgressTracker

FLOAT_DTYPE = np.float64


def _worker(start: int, end: int) -> float:
    """Compute Leibniz partial sum for term indices [start, end).

    Uses numpy vectorised arithmetic. Signs are derived from k % 2
    on int64 arrays so no float precision is lost on the sign bit.
    """
    k = np.arange(start, end, dtype=np.int64)
    signs = np.where(k % 2 == 0, 1.0, -1.0)
    terms = signs / (2.0 * k.astype(FLOAT_DTYPE) + 1.0)
    return float(np.sum(terms))


def compute(n: int, tracker: ProgressTracker) -> float:
    """Compute π approximation via Leibniz to depth N using CPU multiprocessing.

    Dispatches one chunk per CPU core via Pool.starmap. Kahan summation
    is used when accumulating chunk partial sums in the main process.
    Returns 4 * (sum of all terms), i.e. the π approximation.
    """
    from utils.chunker import get_chunks

    chunk_size, num_chunks = get_chunks(n, "cpu")

    chunks: list[tuple[int, int]] = []
    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, n + 1)
        chunks.append((start, end))

    workers = os.cpu_count() or 1
    with multiprocessing.Pool(processes=workers) as pool:
        results = pool.starmap(_worker, chunks)

    # Kahan summation when combining chunk partial sums
    total = 0.0
    compensation = 0.0
    for partial in results:
        y = partial - compensation
        t = total + y
        compensation = (t - total) - y
        total = t
        tracker.tick()

    tracker.done()
    return total * 4.0
