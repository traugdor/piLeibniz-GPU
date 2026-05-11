import cupy as cp

from utils.chunker import get_chunks
from utils.progress import ProgressTracker

FLOAT_DTYPE = cp.float64


def compute(n: int, tracker: ProgressTracker) -> float:
    """Compute π approximation via Leibniz to depth N using CUDA via cupy.

    Dispatches one cupy array per chunk. The chunk offset is a Python int
    (arbitrary precision) added to a local int64 index array, so term indices
    are correct for any N that fits in GPU memory without overflow up to ~9.2e18.
    Kahan summation accumulates chunk results on the host.
    Returns the π approximation.
    """
    chunk_size, num_chunks = get_chunks(n, "cuda")

    total = 0.0
    compensation = 0.0
    for i in range(num_chunks):
        offset = i * chunk_size
        actual_size = min(chunk_size, n + 1 - offset)
        if actual_size <= 0:
            break

        k = cp.arange(actual_size, dtype=cp.int64) + offset
        signs = cp.where(k % 2 == 0, 1.0, -1.0)
        terms = signs / (2.0 * k.astype(FLOAT_DTYPE) + 1.0)
        partial = float(cp.sum(terms))

        y = partial - compensation
        t = total + y
        compensation = (t - total) - y
        total = t

        tracker.tick()

    tracker.done()
    return total * 4.0
