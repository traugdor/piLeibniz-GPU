import numpy as np

from utils.chunker import get_chunks
from utils.progress import ProgressTracker

# Metal Shading Language kernel for Leibniz term computation.
# Uses float32 (Metal's native precision on Apple Silicon consumer GPUs).
# The 64-bit offset is split into two uint32 words to avoid MSL long limitations.
_METAL_KERNEL = """
#include <metal_stdlib>
using namespace metal;

kernel void leibniz_chunk(
    device float *output           [[buffer(0)]],
    constant uint2 &offset_words   [[buffer(1)]],
    uint gid                       [[thread_position_in_grid]]
) {
    ulong k = ((ulong)offset_words.y << 32u) | (ulong)offset_words.x;
    k += (ulong)gid;
    float sign = (k % 2u == 0u) ? 1.0f : -1.0f;
    output[gid] = sign / (2.0f * (float)k + 1.0f);
}
"""


def _compute_metal(n: int, tracker: ProgressTracker) -> float:
    """Compute using Metal GPU via metalcompute.

    Uses float32 on the GPU (Apple Silicon limitation for consumer GPUs).
    Results are upcast to float64 before host accumulation.
    The 64-bit chunk offset is split into two uint32 words for MSL compatibility.
    """
    import metalcompute as mc

    chunk_size, num_chunks = get_chunks(n, "metal")
    dev = mc.Device()
    fn = dev.kernel(_METAL_KERNEL).function("leibniz_chunk")

    print("[metal] Using Metal GPU")

    total = 0.0
    compensation = 0.0

    for i in range(num_chunks):
        offset = int(i * chunk_size)
        actual_size = min(chunk_size, n + 1 - offset)
        if actual_size <= 0:
            break

        output = np.zeros(actual_size, dtype=np.float32)
        offset_words = np.array(
            [offset & 0xFFFFFFFF, (offset >> 32) & 0xFFFFFFFF],
            dtype=np.uint32,
        )
        fn(actual_size, output, offset_words)

        # Upcast to float64 before summing to recover precision
        partial = float(np.sum(output.astype(np.float64)))
        y = partial - compensation
        t = total + y
        compensation = (t - total) - y
        total = t
        tracker.tick()

    tracker.done()
    return total * 4.0


def compute(n: int, tracker: ProgressTracker) -> float:
    """Compute π approximation via Leibniz to depth N using Metal GPU.

    Attempts metalcompute with a Metal Shading Language kernel.
    Falls back to cpu.py if metalcompute is unavailable or fails.
    Logs which path was taken.
    Returns the π approximation.
    """
    try:
        return _compute_metal(n, tracker)
    except Exception as exc:
        print(f"[metal] metalcompute failed ({exc}), falling back to CPU")
        from backends.cpu import compute as cpu_compute

        return cpu_compute(n, tracker)
