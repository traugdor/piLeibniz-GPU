import numpy as np

from utils.progress import ProgressTracker

try:
    import cupy as cp
    FLOAT_DTYPE = cp.float64
except ImportError:
    cp = None  # type: ignore[assignment]
    FLOAT_DTYPE = None

from utils.chunker import get_chunks

_OPENCL_KERNEL = """
__kernel void leibniz_chunk(
    __global double *output,
    const ulong offset,
    const int chunk_size
) {
    int gid = get_global_id(0);
    if (gid >= chunk_size) return;
    ulong k = offset + (ulong)gid;
    double sign = (k % 2 == 0) ? 1.0 : -1.0;
    output[gid] = sign / (2.0 * (double)k + 1.0);
}
"""


def _compute_cupy(n: int, tracker: ProgressTracker) -> float:
    """Compute via cupy ROCm build. Identical logic to cuda.py."""
    import cupy as _cp

    chunk_size, num_chunks = get_chunks(n, "rocm")
    total = 0.0
    compensation = 0.0

    for i in range(num_chunks):
        offset = i * chunk_size
        actual_size = min(chunk_size, n + 1 - offset)
        if actual_size <= 0:
            break

        k = _cp.arange(actual_size, dtype=_cp.int64) + offset
        signs = _cp.where(k % 2 == 0, 1.0, -1.0)
        terms = signs / (2.0 * k.astype(FLOAT_DTYPE) + 1.0)
        partial = float(_cp.sum(terms))

        y = partial - compensation
        t = total + y
        compensation = (t - total) - y
        total = t
        tracker.tick()

    tracker.done()
    return total * 4.0


def _compute_opencl(n: int, tracker: ProgressTracker) -> float:
    """Compute via pyopencl with an explicit Leibniz OpenCL C kernel.

    The GPU reduces each chunk to a scalar via pyopencl.array.sum() so only
    one float64 transfers back to host per chunk instead of the full chunk buffer.
    """
    try:
        import pyopencl as cl
        import pyopencl.array as cl_array
    except ImportError as exc:
        raise ImportError(
            "Neither cupy nor pyopencl is available. "
            "Install one to use the ROCm backend."
        ) from exc

    chunk_size, num_chunks = get_chunks(n, "rocm")
    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    prg = cl.Program(ctx, _OPENCL_KERNEL).build()
    kernel = cl.Kernel(prg, "leibniz_chunk")

    # Pre-allocate GPU buffer once for the largest possible chunk.
    output_arr = cl_array.empty(queue, (chunk_size,), dtype=np.float64)

    total = 0.0
    compensation = 0.0

    for i in range(num_chunks):
        offset = int(i * chunk_size)
        actual_size = min(chunk_size, n + 1 - offset)
        if actual_size <= 0:
            break

        # Kernel writes element-wise terms into output_arr[0:actual_size].
        kernel(queue, (actual_size,), None, output_arr.data, np.uint64(offset), np.int32(actual_size))

        # GPU-side reduction — only a scalar crosses PCIe per chunk.
        partial = float(cl_array.sum(output_arr[:actual_size]).get())

        y = partial - compensation
        t = total + y
        compensation = (t - total) - y
        total = t
        tracker.tick()

    tracker.done()
    return total * 4.0


def compute(n: int, tracker: ProgressTracker) -> float:
    """Compute π approximation via Leibniz to depth N using ROCm.

    Tries cupy ROCm build first; falls back to pyopencl with an explicit
    OpenCL C kernel. Logs which path was taken.
    Returns the π approximation.
    """
    try:
        import cupy  # noqa: F401

        print("[rocm] Using cupy ROCm")
        return _compute_cupy(n, tracker)
    except ImportError:
        print("[rocm] cupy unavailable, using pyopencl")
        return _compute_opencl(n, tracker)
