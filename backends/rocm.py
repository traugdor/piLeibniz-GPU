import numpy as np

from utils.progress import ProgressTracker

try:
    import cupy as cp
    FLOAT_DTYPE = cp.float64
except ImportError:
    cp = None  # type: ignore[assignment]
    FLOAT_DTYPE = None

from utils.chunker import get_chunks

# Each work-group reduces _LOCAL_SIZE threads down to one partial sum.
# The strided loop lets each thread cover multiple elements, so any chunk
# size works without a separate bounds-check pass.
_LOCAL_SIZE = 256

_OPENCL_KERNEL = """
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define LOCAL_SIZE 256

__kernel __attribute__((reqd_work_group_size(LOCAL_SIZE, 1, 1)))
void leibniz_reduce(
    __global double *group_sums,
    const ulong offset,
    const int chunk_size
) {
    __local double local_buf[LOCAL_SIZE];
    int lid = get_local_id(0);
    int gid = get_global_id(0);
    int global_size = get_global_size(0);

    double acc = 0.0;
    for (int i = gid; i < chunk_size; i += global_size) {
        ulong k = offset + (ulong)i;
        double sign = (k % 2 == 0) ? 1.0 : -1.0;
        acc += sign / (2.0 * (double)k + 1.0);
    }

    local_buf[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = LOCAL_SIZE / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            local_buf[lid] += local_buf[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        group_sums[get_group_id(0)] = local_buf[0];
    }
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
    """Compute via pyopencl with a parallel-reduction Leibniz kernel.

    Each work-group of LOCAL_SIZE threads reduces its slice to one value via
    shared memory.  Only (chunk_size / LOCAL_SIZE) float64 values cross PCIe
    per chunk (~8 MB vs ~2 GB with a naive element-wise copy).
    """
    try:
        import pyopencl as cl
    except ImportError as exc:
        raise ImportError(
            "Neither cupy nor pyopencl is available. "
            "Install one to use the ROCm backend."
        ) from exc

    chunk_size, num_chunks = get_chunks(n, "rocm")
    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    prg = cl.Program(ctx, _OPENCL_KERNEL).build()
    kernel = cl.Kernel(prg, "leibniz_reduce")
    mf = cl.mem_flags

    # Worst-case number of work-groups across all chunks.
    max_groups = (chunk_size + _LOCAL_SIZE - 1) // _LOCAL_SIZE
    group_sums_buf = cl.Buffer(ctx, mf.WRITE_ONLY, max_groups * 8)
    group_sums_np = np.empty(max_groups, dtype=np.float64)

    total = 0.0
    compensation = 0.0

    for i in range(num_chunks):
        offset = int(i * chunk_size)
        actual_size = min(chunk_size, n + 1 - offset)
        if actual_size <= 0:
            break

        num_groups = (actual_size + _LOCAL_SIZE - 1) // _LOCAL_SIZE
        global_size = num_groups * _LOCAL_SIZE

        kernel(queue, (global_size,), (_LOCAL_SIZE,), group_sums_buf, np.uint64(offset), np.int32(actual_size))
        cl.enqueue_copy(queue, group_sums_np[:num_groups], group_sums_buf)
        queue.finish()

        # Sum ~1M group results on CPU — trivial compared to the GPU work.
        partial = float(np.sum(group_sums_np[:num_groups]))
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
