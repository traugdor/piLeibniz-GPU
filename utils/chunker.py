import math
import os

VRAM_TARGET_FRACTION = 0.25
BYTES_PER_FLOAT64 = 8
BYTES_PER_FLOAT32 = 4
MIN_CHUNK_SIZE = 1


def get_chunks(n: int, backend_type: str) -> tuple[int, int]:
    """Return (chunk_size, num_chunks) for the given depth and backend type.

    N+1 total terms (k=0 through k=N) are divided into chunks.
    GPU backends size chunks to fit VRAM_TARGET_FRACTION of free VRAM in float64.
    CPU backend sizes chunks for one chunk per core.
    chunk_size is clamped to MIN_CHUNK_SIZE.
    """
    if backend_type == "cuda":
        chunk_size = _gpu_chunk_size_cupy()
    elif backend_type == "rocm":
        chunk_size = _gpu_chunk_size_rocm()
    elif backend_type == "metal":
        chunk_size = _gpu_chunk_size_metal()
    elif backend_type == "cpu":
        chunk_size = _cpu_chunk_size(n)
    else:
        raise ValueError(f"Unknown backend_type: {backend_type!r}")

    chunk_size = max(MIN_CHUNK_SIZE, chunk_size)
    num_chunks = math.ceil((n + 1) / chunk_size)
    return chunk_size, num_chunks


def _gpu_chunk_size_cupy() -> int:
    """Return chunk size targeting VRAM_TARGET_FRACTION of free VRAM (cupy)."""
    import cupy

    free_bytes, _ = cupy.cuda.Device().mem_info
    return int(free_bytes * VRAM_TARGET_FRACTION / BYTES_PER_FLOAT64)


def _gpu_chunk_size_rocm() -> int:
    """Return chunk size for ROCm: cupy if available, pyopencl otherwise."""
    try:
        import cupy

        free_bytes, _ = cupy.cuda.Device().mem_info
        return int(free_bytes * VRAM_TARGET_FRACTION / BYTES_PER_FLOAT64)
    except ImportError:
        pass

    import pyopencl as cl

    for plat in cl.get_platforms():
        name = plat.name.lower()
        if "amd" in name or "advanced micro devices" in name:
            devices = plat.get_devices()
            if devices:
                return int(devices[0].global_mem_size * VRAM_TARGET_FRACTION / BYTES_PER_FLOAT64)

    return int(4 * 1024 ** 3 * VRAM_TARGET_FRACTION / BYTES_PER_FLOAT64)


def _gpu_chunk_size_metal() -> int:
    """Return chunk size targeting VRAM_TARGET_FRACTION of Metal device working set.

    Uses float32 element size since the Metal kernel allocates float32 arrays.
    """
    import metalcompute as mc

    dev = mc.Device()
    free_bytes = dev.recommended_max_working_set_size
    return int(free_bytes * VRAM_TARGET_FRACTION / BYTES_PER_FLOAT32)


def _cpu_chunk_size(n: int) -> int:
    """Return chunk size: one chunk per CPU core."""
    cores = os.cpu_count() or 1
    return (n + 1) // cores
