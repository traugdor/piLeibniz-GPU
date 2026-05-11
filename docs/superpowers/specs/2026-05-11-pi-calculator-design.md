# pi_calculator Design Spec
**Date:** 2026-05-11  
**Status:** Approved

---

## Overview

`pi_calculator` is a Python 3.10+ CLI application that computes π using the Leibniz formula in parallel across available hardware. It serves two purposes: benchmarking parallel hardware performance and exploring the accuracy of the Leibniz series on modern consumer hardware at arbitrary depth.

**Leibniz formula:**  
π/4 = Σ_{k=0}^{N} (−1)^k / (2k+1)

"Depth N" means computing N+1 terms: k=0 through k=N.

---

## Project Structure

```
/
    main.py
    detect.py
    backends/
        __init__.py
        cpu.py
        cuda.py
        rocm.py
        metal.py
    utils/
        __init__.py
        progress.py
        chunker.py
    docs/
        superpowers/
            specs/
                2026-05-11-pi-calculator-design.md
    README.md
```

---

## Architecture

**Approach:** Thin module interface (Approach A). Each backend exposes one public function. The backend owns its chunking loop internally. `main.py` holds a reference to the selected backend module and calls into it directly.

**Data flow per calculation:**
1. User enters N at prompt
2. `main.py` constructs a `ProgressTracker(total_chunks)` and calls `backend.compute(n, tracker)`
3. Backend calls `chunker.get_chunks(n, backend_type)` → `(chunk_size: int, num_chunks: int)`
4. Backend loops over chunks, accumulates partial sums, calls `tracker.tick()` after each chunk
5. Backend returns `pi_approx: float`
6. `main.py` records elapsed time, computes error vs `math.pi`, counts correct digits, prints results

**Numeric precision:**  
`float64` throughout (Python `float` / numpy `float64` / cupy `float64`). Each backend uses **Kahan compensated summation** within each chunk to maximise accuracy on consumer hardware.

---

## Detection Logic (`detect.py`)

Probes run in priority order:

1. **CUDA** — checks `nvidia-smi` via subprocess, then attempts `import cupy`. If both succeed, select `cuda.py`.
2. **ROCm** — checks `rocm-smi` via subprocess, then attempts cupy ROCm build import, then `pyopencl` fallback. If any succeed, select `rocm.py`.
3. **Apple Silicon** — checks `platform.processor()` and `platform.system()` for Apple Silicon, then attempts `import metalcompute`. If found, select `metal.py`. If `metalcompute` unavailable, select `cpu.py`.
4. **CPU** — always succeeds. Final fallback.

pip installs happen inside each probe before the import retry. If a pip install succeeds but the import still fails (e.g., driver mismatch), the probe catches the exception, logs a warning, and falls through to the next probe.

Prints one line on completion, e.g.:
```
[backend] CUDA selected: nvidia-smi found, cupy imported successfully
[backend] CPU selected: no GPU hardware detected
```

Returns the backend module object.

---

## Utility Modules

### `chunker.py`

```python
def get_chunks(n: int, backend_type: str) -> tuple[int, int]:
    """Return (chunk_size, num_chunks) for the given depth and backend."""
```

- **GPU backends** (`cuda`, `rocm`, `metal`): query available VRAM, target `VRAM_TARGET_FRACTION = 0.25` (25%) per chunk. Chunk size = `floor(vram * 0.25 / 8)` (8 bytes per float64 element).
- **CPU backend**: chunk size = `n // os.cpu_count()`, one chunk per core per dispatch.
- Chunk size clamped to minimum of 1 to handle very small N gracefully.
- `num_chunks = ceil(n / chunk_size)`.
- Chunk offsets are always Python `int` (arbitrary precision). GPU kernels receive the offset as a scalar added to a local `int64` index array within the chunk. This means N is unbounded — no fixed-width overflow anywhere in the pipeline.

### `progress.py`

```python
class ProgressTracker:
    def __init__(self, total_chunks: int) -> None: ...
    def tick(self) -> None: ...
    def done(self) -> None: ...
```

- Uses `multiprocessing.Value` counter — safe across processes and threads.
- `tick()` increments the counter and prints a dot each time completed fraction crosses a `1/PROGRESS_DOTS` boundary.
- `done()` prints `" done\n"` with `flush=True`.
- `PROGRESS_DOTS = 10` — always 0–10 dots regardless of chunk count.

---

## Backends

All backends expose:

```python
def compute(n: int, tracker: ProgressTracker) -> float:
    """Compute π approximation via Leibniz to depth N. Returns pi_approx."""
```

### `cpu.py`

- `multiprocessing.Pool` with `os.cpu_count()` workers.
- Each worker receives `(start: int, end: int)` and computes its slice using Kahan summation.
- Workers dispatched via `pool.starmap` (all chunks in parallel).
- `tracker.tick()` called in main process after each batch completes.

### `cuda.py`

- cupy array per chunk: `k = cupy.arange(chunk_size, dtype=cupy.int64) + offset`
- Terms: `(-1)**k / (2*k + 1)` vectorised, summed with `cupy.sum()`
- Result pulled to host and accumulated in a Python `float`
- `tracker.tick()` after each chunk dispatch

### `rocm.py`

- Tries cupy ROCm build first (identical code path to `cuda.py`, different install).
- Falls back to a pyopencl kernel string implementing vectorised Leibniz + Kahan accumulation in OpenCL C.
- Logs which path was taken at startup (e.g., `"[rocm] Using cupy ROCm"` or `"[rocm] cupy unavailable, using pyopencl"`).
- Same chunk dispatch and progress pattern as `cuda.py`.

### `metal.py`

- Attempts `metalcompute` with a Metal Shading Language kernel.
- Falls back to `cpu.py`'s `compute()` directly if `metalcompute` is unavailable or device query fails.
- Logs which path was taken (e.g., `"[metal] Using Metal GPU"` or `"[metal] metalcompute unavailable, falling back to CPU"`).

---

## Error Handling

**Mid-calculation GPU exception** (including OOM):
- `main.py` wraps each `backend.compute()` call in `try/except Exception`
- On exception: prints full traceback via `traceback.print_exc()`
- Prints human-readable message: `"Fatal error in GPU backend — exiting. Address the above exception before retrying."`
- Calls `sys.exit(1)`

**Detection fallthrough:** handled inside `detect.py` — warns and continues to next probe.

**Input validation:** rejects floats, negatives, and non-numeric strings with a clear error message and re-prompt.

---

## `main.py`

**Startup sequence:**
1. Call `detect.detect_backend()` → prints backend selection, installs packages, returns module
2. Enter prompt loop

**Prompt loop:**
```
Enter depth N (0 to exit): _
```

**Per-calculation output:**
```
Computing π to depth 1,000,000,000 on CUDA...
.......... done

π ≈ 3.1415926526  (computed)
π =  3.1415926536  (reference)
error:  1.0e-09
correct digits: 9
elapsed: 4.231s
```

`correct_digits` = `max(0, floor(-log10(abs(computed - math.pi))))`, capped at 15 (float64 precision limit).

---

## Constants

Each file exposes tuning constants as named module-level constants:

| File | Constant | Value |
|------|----------|-------|
| `chunker.py` | `VRAM_TARGET_FRACTION` | `0.25` |
| `progress.py` | `PROGRESS_DOTS` | `10` |
| `cuda.py` | `FLOAT_DTYPE` | `cupy.float64` |
| `rocm.py` | `FLOAT_DTYPE` | `cupy.float64` |
| `cpu.py` | `FLOAT_DTYPE` | `numpy.float64` |

---

## Requirements

- Python 3.10+
- Windows, Linux, and macOS compatible
- All pip installs at startup, before any user prompts
- Type hints on all functions
- Docstrings on all functions
- No external config files
- README.md explaining how it works

---

## Non-Goals

- Arbitrary precision arithmetic (e.g., `mpmath`) — float64 only
- Distributed computing across multiple machines
- GUI
