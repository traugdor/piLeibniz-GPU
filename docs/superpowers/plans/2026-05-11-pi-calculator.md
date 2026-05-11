# pi_calculator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python CLI that computes π via the Leibniz formula in parallel across CPU, CUDA, ROCm, and Apple Metal backends, with hardware auto-detection and accuracy/timing metrics.

**Architecture:** Thin module interface — each backend exposes `compute(n, tracker) -> float` and owns its internal chunking loop. `detect.py` probes hardware at startup and returns the best backend module. `main.py` drives the REPL loop and handles output formatting. Kahan compensated summation is used when accumulating chunk results. All N values are Python `int` (arbitrary precision).

**Tech Stack:** Python 3.10+, numpy, cupy (CUDA/ROCm), pyopencl (ROCm fallback), metalcompute (Apple Silicon), multiprocessing (CPU), pytest

---

## File Map

| Path | Responsibility |
|------|---------------|
| `main.py` | REPL loop, output formatting, error handling |
| `detect.py` | Hardware probing, pip installs, backend selection |
| `backends/__init__.py` | Empty package marker |
| `backends/cpu.py` | CPU multiprocessing backend |
| `backends/cuda.py` | NVIDIA CUDA backend via cupy |
| `backends/rocm.py` | AMD ROCm backend via cupy-ROCm or pyopencl |
| `backends/metal.py` | Apple Silicon Metal backend via metalcompute |
| `utils/__init__.py` | Empty package marker |
| `utils/progress.py` | Process/thread-safe dot-progress printer |
| `utils/chunker.py` | VRAM/CPU-aware chunk size calculator |
| `tests/__init__.py` | Empty package marker |
| `tests/test_progress.py` | ProgressTracker unit tests |
| `tests/test_chunker.py` | get_chunks unit tests |
| `tests/test_cpu.py` | CPU backend unit tests |
| `tests/test_cuda.py` | CUDA backend unit tests (mocked cupy) |
| `tests/test_rocm.py` | ROCm backend unit tests (mocked cupy/pyopencl) |
| `tests/test_metal.py` | Metal backend unit tests (mocked metalcompute) |
| `tests/test_detect.py` | Detection logic unit tests (mocked subprocess/imports) |
| `tests/test_main.py` | Input validation and output formatting unit tests |
| `README.md` | Usage and architecture documentation |

---

## Task 1: Project Scaffolding

**Files:**
- Create: `backends/__init__.py`
- Create: `utils/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create all package markers and stub files**

```bash
# Run from project root C:\Users\joelt\source\repos\Pi
mkdir backends utils tests
# Then create empty __init__.py files in each
```

Create `backends/__init__.py` (empty):
```python
```

Create `utils/__init__.py` (empty):
```python
```

Create `tests/__init__.py` (empty):
```python
```

- [ ] **Step 2: Install pytest**

```bash
pip install pytest numpy
```

Expected: pytest and numpy installed successfully.

- [ ] **Step 3: Verify structure**

```bash
python -c "import backends; import utils; print('OK')"
```

Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git init
git add backends/__init__.py utils/__init__.py tests/__init__.py
git commit -m "chore: scaffold project package structure"
```

---

## Task 2: ProgressTracker (`utils/progress.py`)

**Files:**
- Create: `utils/progress.py`
- Create: `tests/test_progress.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_progress.py`:

```python
import io
import math
import sys
from unittest.mock import patch

import pytest

from utils.progress import PROGRESS_DOTS, ProgressTracker


def test_no_output_before_any_tick():
    tracker = ProgressTracker(10)
    output = io.StringIO()
    with patch("sys.stdout", new=output):
        pass
    assert output.getvalue() == ""


def test_ten_chunks_prints_ten_dots():
    tracker = ProgressTracker(10)
    output = io.StringIO()
    with patch("sys.stdout", new=output):
        for _ in range(10):
            tracker.tick()
    assert output.getvalue() == "." * 10


def test_done_prints_done():
    tracker = ProgressTracker(1)
    output = io.StringIO()
    with patch("sys.stdout", new=output):
        tracker.done()
    assert output.getvalue() == " done\n"


def test_three_chunks_prints_ten_dots_total():
    """3 chunks still produce 10 dots spread across ticks."""
    tracker = ProgressTracker(3)
    output = io.StringIO()
    with patch("sys.stdout", new=output):
        tracker.tick()   # 1/3 = 33% → floor(3.33) = 3 dots
        tracker.tick()   # 2/3 = 66% → floor(6.67) = 6 total (3 more)
        tracker.tick()   # 3/3 = 100% → floor(10) = 10 total (4 more)
    assert output.getvalue() == "." * 10


def test_one_hundred_chunks_prints_exactly_ten_dots():
    tracker = ProgressTracker(100)
    output = io.StringIO()
    with patch("sys.stdout", new=output):
        for _ in range(100):
            tracker.tick()
    assert output.getvalue().count(".") == PROGRESS_DOTS


def test_progress_dots_constant_is_ten():
    assert PROGRESS_DOTS == 10
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_progress.py -v
```

Expected: `ModuleNotFoundError: No module named 'utils.progress'`

- [ ] **Step 3: Implement `utils/progress.py`**

```python
import math
import multiprocessing
import sys

PROGRESS_DOTS = 10


class ProgressTracker:
    """Thread- and process-safe progress tracker that prints dots to stdout."""

    def __init__(self, total_chunks: int) -> None:
        """Initialize tracker for the given total number of chunks."""
        self._total = total_chunks
        self._completed = multiprocessing.Value("i", 0)
        self._dots_printed = multiprocessing.Value("i", 0)

    def tick(self) -> None:
        """Record one completed chunk; print a dot if a threshold is crossed."""
        with self._completed.get_lock():
            self._completed.value += 1
            completed = self._completed.value

        dots_target = math.floor(completed / self._total * PROGRESS_DOTS)

        with self._dots_printed.get_lock():
            current = self._dots_printed.value
            new_dots = dots_target - current
            if new_dots > 0:
                self._dots_printed.value = dots_target
                sys.stdout.write("." * new_dots)
                sys.stdout.flush()

    def done(self) -> None:
        """Print the completion marker."""
        sys.stdout.write(" done\n")
        sys.stdout.flush()
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_progress.py -v
```

Expected: All 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add utils/progress.py tests/test_progress.py
git commit -m "feat: add ProgressTracker with dot-per-threshold progress printing"
```

---

## Task 3: Chunker (`utils/chunker.py`)

**Files:**
- Create: `utils/chunker.py`
- Create: `tests/test_chunker.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_chunker.py`:

```python
import math
from unittest.mock import MagicMock, patch

import pytest

from utils.chunker import BYTES_PER_FLOAT64, MIN_CHUNK_SIZE, VRAM_TARGET_FRACTION, get_chunks


def test_cpu_chunk_size_is_n_plus_one_divided_by_cores():
    with patch("os.cpu_count", return_value=4):
        chunk_size, num_chunks = get_chunks(1000, "cpu")
    # (1000+1) // 4 = 250
    assert chunk_size == 250


def test_cpu_num_chunks_covers_all_terms():
    with patch("os.cpu_count", return_value=4):
        chunk_size, num_chunks = get_chunks(1000, "cpu")
    # num_chunks * chunk_size must cover all n+1 terms
    assert chunk_size * num_chunks >= 1001


def test_cpu_minimum_chunk_size_one_for_zero_n():
    with patch("os.cpu_count", return_value=8):
        chunk_size, num_chunks = get_chunks(0, "cpu")
    assert chunk_size == MIN_CHUNK_SIZE
    assert num_chunks == 1


def test_cuda_chunk_size_targets_vram_fraction():
    mock_cupy = MagicMock()
    free_bytes = 8 * 1024 ** 3  # 8 GB
    mock_cupy.cuda.Device.return_value.mem_info = (free_bytes, 12 * 1024 ** 3)
    with patch.dict("sys.modules", {"cupy": mock_cupy}):
        chunk_size, _ = get_chunks(10 ** 9, "cuda")
    expected = int(free_bytes * VRAM_TARGET_FRACTION / BYTES_PER_FLOAT64)
    assert chunk_size == expected


def test_chunk_size_never_below_minimum():
    mock_cupy = MagicMock()
    mock_cupy.cuda.Device.return_value.mem_info = (0, 0)  # 0 free bytes
    with patch.dict("sys.modules", {"cupy": mock_cupy}):
        chunk_size, _ = get_chunks(1000, "cuda")
    assert chunk_size >= MIN_CHUNK_SIZE


def test_vram_target_fraction_constant():
    assert VRAM_TARGET_FRACTION == 0.25


def test_bytes_per_float64_constant():
    assert BYTES_PER_FLOAT64 == 8
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_chunker.py -v
```

Expected: `ModuleNotFoundError: No module named 'utils.chunker'`

- [ ] **Step 3: Implement `utils/chunker.py`**

```python
import math
import os

VRAM_TARGET_FRACTION = 0.25
BYTES_PER_FLOAT64 = 8
MIN_CHUNK_SIZE = 1


def get_chunks(n: int, backend_type: str) -> tuple[int, int]:
    """Return (chunk_size, num_chunks) for the given depth and backend type.

    N+1 total terms (k=0 through k=N) are divided into chunks.
    GPU backends size chunks to fit VRAM_TARGET_FRACTION of free VRAM.
    CPU backend sizes chunks for one chunk per core.
    chunk_size is clamped to MIN_CHUNK_SIZE.
    """
    if backend_type in ("cuda", "rocm"):
        chunk_size = _gpu_chunk_size_cupy()
    elif backend_type == "metal":
        chunk_size = _gpu_chunk_size_metal()
    else:
        chunk_size = _cpu_chunk_size(n)

    chunk_size = max(MIN_CHUNK_SIZE, chunk_size)
    num_chunks = math.ceil((n + 1) / chunk_size)
    return chunk_size, num_chunks


def _gpu_chunk_size_cupy() -> int:
    """Return chunk size targeting VRAM_TARGET_FRACTION of free VRAM (cupy)."""
    import cupy

    free_bytes, _ = cupy.cuda.Device().mem_info
    return max(MIN_CHUNK_SIZE, int(free_bytes * VRAM_TARGET_FRACTION / BYTES_PER_FLOAT64))


def _gpu_chunk_size_metal() -> int:
    """Return chunk size targeting VRAM_TARGET_FRACTION of Metal device working set."""
    import metalcompute as mc

    dev = mc.Device()
    free_bytes = dev.recommended_max_working_set_size
    return max(MIN_CHUNK_SIZE, int(free_bytes * VRAM_TARGET_FRACTION / BYTES_PER_FLOAT64))


def _cpu_chunk_size(n: int) -> int:
    """Return chunk size: one chunk per CPU core."""
    cores = os.cpu_count() or 1
    return max(MIN_CHUNK_SIZE, (n + 1) // cores)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_chunker.py -v
```

Expected: All 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add utils/chunker.py tests/test_chunker.py
git commit -m "feat: add VRAM- and CPU-aware chunk size calculator"
```

---

## Task 4: CPU Backend (`backends/cpu.py`)

**Files:**
- Create: `backends/cpu.py`
- Create: `tests/test_cpu.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_cpu.py`:

```python
import math
from unittest.mock import MagicMock, patch

import pytest

from backends.cpu import _worker, compute


def test_worker_single_term_k0():
    # k=0: term = (+1) / (2*0+1) = 1.0
    assert _worker(0, 1) == pytest.approx(1.0)


def test_worker_two_terms_k0_k1():
    # k=0: 1.0, k=1: -1/3  → sum = 2/3
    assert _worker(0, 2) == pytest.approx(2 / 3)


def test_worker_odd_start():
    # k=1: -1/3, k=2: +1/5 → sum = -1/3 + 1/5 = -2/15
    assert _worker(1, 3) == pytest.approx(-1 / 3 + 1 / 5)


def test_compute_returns_value_close_to_pi():
    tracker = MagicMock()
    result = compute(10_000, tracker)
    assert abs(result - math.pi) < 1e-3


def test_compute_calls_tick_once_per_chunk():
    tracker = MagicMock()
    with patch("utils.chunker.get_chunks", return_value=(5_000, 2)):
        result = compute(10_000, tracker)
    assert tracker.tick.call_count == 2


def test_compute_calls_done_once():
    tracker = MagicMock()
    result = compute(100, tracker)
    tracker.done.assert_called_once()


def test_compute_result_times_four_close_to_pi():
    tracker = MagicMock()
    result = compute(1_000, tracker)
    # result is already pi_approx (4 * partial_sum)
    assert abs(result - math.pi) < 0.01
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_cpu.py -v
```

Expected: `ModuleNotFoundError: No module named 'backends.cpu'`

- [ ] **Step 3: Implement `backends/cpu.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_cpu.py -v
```

Expected: All 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backends/cpu.py tests/test_cpu.py
git commit -m "feat: add CPU multiprocessing backend with Kahan summation"
```

---

## Task 5: CUDA Backend (`backends/cuda.py`)

**Files:**
- Create: `backends/cuda.py`
- Create: `tests/test_cuda.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_cuda.py`:

```python
import math
import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _make_cupy_mock() -> ModuleType:
    """Return a mock cupy that delegates array ops to numpy."""
    cp = MagicMock()
    cp.int64 = np.int64
    cp.float64 = np.float64

    def arange(size, dtype=None):
        return np.arange(size, dtype=dtype)

    def where(cond, x, y):
        return np.where(cond, x, y)

    def sum(arr):
        return np.sum(arr)

    cp.arange.side_effect = arange
    cp.where.side_effect = where
    cp.sum.side_effect = sum
    return cp


def test_compute_returns_value_close_to_pi():
    cp_mock = _make_cupy_mock()
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        import backends.cuda as cuda_mod
        reload(cuda_mod)
        tracker = MagicMock()
        with patch("utils.chunker.get_chunks", return_value=(5_000, 2)):
            result = cuda_mod.compute(10_000, tracker)
    assert abs(result - math.pi) < 1e-3


def test_compute_calls_tick_once_per_chunk():
    cp_mock = _make_cupy_mock()
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        import backends.cuda as cuda_mod
        reload(cuda_mod)
        tracker = MagicMock()
        with patch("utils.chunker.get_chunks", return_value=(5_000, 2)):
            cuda_mod.compute(10_000, tracker)
    assert tracker.tick.call_count == 2


def test_compute_calls_done_once():
    cp_mock = _make_cupy_mock()
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        import backends.cuda as cuda_mod
        reload(cuda_mod)
        tracker = MagicMock()
        with patch("utils.chunker.get_chunks", return_value=(5_000, 2)):
            cuda_mod.compute(10_000, tracker)
    tracker.done.assert_called_once()


def test_float_dtype_constant_is_float64():
    cp_mock = _make_cupy_mock()
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        import backends.cuda as cuda_mod
        reload(cuda_mod)
    assert cuda_mod.FLOAT_DTYPE == np.float64
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_cuda.py -v
```

Expected: `ModuleNotFoundError: No module named 'backends.cuda'`

- [ ] **Step 3: Implement `backends/cuda.py`**

```python
import cupy as cp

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
    from utils.chunker import get_chunks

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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_cuda.py -v
```

Expected: All 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backends/cuda.py tests/test_cuda.py
git commit -m "feat: add CUDA backend via cupy with Kahan host accumulation"
```

---

## Task 6: ROCm Backend (`backends/rocm.py`)

**Files:**
- Create: `backends/rocm.py`
- Create: `tests/test_rocm.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_rocm.py`:

```python
import math
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _make_cupy_mock() -> ModuleType:
    cp = MagicMock()
    cp.int64 = np.int64
    cp.float64 = np.float64
    cp.arange.side_effect = lambda s, dtype=None: np.arange(s, dtype=dtype)
    cp.where.side_effect = np.where
    cp.sum.side_effect = np.sum
    return cp


def test_compute_uses_cupy_when_available():
    cp_mock = _make_cupy_mock()
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        import backends.rocm as rocm_mod
        reload(rocm_mod)
        tracker = MagicMock()
        with patch("utils.chunker.get_chunks", return_value=(5_000, 2)):
            result = rocm_mod.compute(10_000, tracker)
    assert abs(result - math.pi) < 1e-3


def test_compute_falls_back_to_opencl_when_cupy_missing(capsys):
    opencl_result = [0.0]

    def fake_opencl_compute(n, tracker):
        opencl_result[0] = math.pi  # simulate correct result
        tracker.tick()
        tracker.tick()
        tracker.done()
        return math.pi

    with patch.dict("sys.modules", {"cupy": None}):
        from importlib import reload
        import backends.rocm as rocm_mod
        reload(rocm_mod)
        tracker = MagicMock()
        with patch.object(rocm_mod, "_compute_opencl", side_effect=fake_opencl_compute):
            result = rocm_mod.compute(10_000, tracker)
    assert result == math.pi


def test_compute_calls_done_once_via_cupy():
    cp_mock = _make_cupy_mock()
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        import backends.rocm as rocm_mod
        reload(rocm_mod)
        tracker = MagicMock()
        with patch("utils.chunker.get_chunks", return_value=(5_000, 2)):
            rocm_mod.compute(10_000, tracker)
    tracker.done.assert_called_once()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_rocm.py -v
```

Expected: `ModuleNotFoundError: No module named 'backends.rocm'`

- [ ] **Step 3: Implement `backends/rocm.py`**

```python
import numpy as np

from utils.progress import ProgressTracker

try:
    import cupy as cp
    FLOAT_DTYPE = cp.float64
except ImportError:
    cp = None  # type: ignore[assignment]
    FLOAT_DTYPE = None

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
    """Compute via cupy (ROCm build). Identical logic to cuda.py."""
    import cupy as _cp

    from utils.chunker import get_chunks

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
        terms = signs / (2.0 * k.astype(_cp.float64) + 1.0)
        partial = float(_cp.sum(terms))

        y = partial - compensation
        t = total + y
        compensation = (t - total) - y
        total = t
        tracker.tick()

    tracker.done()
    return total * 4.0


def _compute_opencl(n: int, tracker: ProgressTracker) -> float:
    """Compute via pyopencl with an explicit Leibniz OpenCL C kernel."""
    import pyopencl as cl

    from utils.chunker import get_chunks

    chunk_size, num_chunks = get_chunks(n, "rocm")
    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    prg = cl.Program(ctx, _OPENCL_KERNEL).build()
    mf = cl.mem_flags

    total = 0.0
    compensation = 0.0

    for i in range(num_chunks):
        offset = int(i * chunk_size)
        actual_size = min(chunk_size, n + 1 - offset)
        if actual_size <= 0:
            break

        output_np = np.zeros(actual_size, dtype=np.float64)
        output_buf = cl.Buffer(ctx, mf.WRITE_ONLY, output_np.nbytes)

        prg.leibniz_chunk(
            queue,
            (actual_size,),
            None,
            output_buf,
            np.uint64(offset),
            np.int32(actual_size),
        )
        cl.enqueue_copy(queue, output_np, output_buf)
        queue.finish()

        partial = float(np.sum(output_np))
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_rocm.py -v
```

Expected: All 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backends/rocm.py tests/test_rocm.py
git commit -m "feat: add ROCm backend with cupy and pyopencl fallback"
```

---

## Task 7: Metal Backend (`backends/metal.py`)

**Files:**
- Create: `backends/metal.py`
- Create: `tests/test_metal.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_metal.py`:

```python
import math
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest


def _make_metalcompute_mock(chunk_size: int = 5_000) -> MagicMock:
    """Return a mock metalcompute module."""
    mc = MagicMock()
    mc.Device.return_value.recommended_max_working_set_size = 8 * 1024 ** 3

    def fake_fn(thread_count, output_array, offset_words):
        """Simulate Metal kernel: fill output with Leibniz terms."""
        offset = int(offset_words[0]) | (int(offset_words[1]) << 32)
        for i in range(thread_count):
            k = offset + i
            sign = 1.0 if k % 2 == 0 else -1.0
            output_array[i] = sign / (2.0 * k + 1.0)

    kernel_fn = MagicMock(side_effect=fake_fn)
    mc.Device.return_value.kernel.return_value.function.return_value = kernel_fn
    return mc


def test_compute_uses_metal_when_available():
    mc_mock = _make_metalcompute_mock()
    with patch.dict("sys.modules", {"metalcompute": mc_mock}):
        from importlib import reload
        import backends.metal as metal_mod
        reload(metal_mod)
        tracker = MagicMock()
        with patch("utils.chunker.get_chunks", return_value=(5_000, 2)):
            result = metal_mod.compute(10_000, tracker)
    assert abs(result - math.pi) < 1e-2


def test_compute_falls_back_to_cpu_when_metalcompute_missing():
    with patch.dict("sys.modules", {"metalcompute": None}):
        from importlib import reload
        import backends.metal as metal_mod
        reload(metal_mod)
        tracker = MagicMock()
        with patch("backends.cpu.compute", return_value=math.pi) as cpu_mock:
            result = metal_mod.compute(10_000, tracker)
    cpu_mock.assert_called_once_with(10_000, tracker)
    assert result == math.pi


def test_compute_calls_done_once_via_metal():
    mc_mock = _make_metalcompute_mock()
    with patch.dict("sys.modules", {"metalcompute": mc_mock}):
        from importlib import reload
        import backends.metal as metal_mod
        reload(metal_mod)
        tracker = MagicMock()
        with patch("utils.chunker.get_chunks", return_value=(5_000, 2)):
            metal_mod.compute(10_000, tracker)
    tracker.done.assert_called_once()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_metal.py -v
```

Expected: `ModuleNotFoundError: No module named 'backends.metal'`

- [ ] **Step 3: Implement `backends/metal.py`**

```python
import numpy as np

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
    """Compute using Metal GPU via metalcompute."""
    import metalcompute as mc

    from utils.chunker import get_chunks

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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_metal.py -v
```

Expected: All 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backends/metal.py tests/test_metal.py
git commit -m "feat: add Metal backend with MSL kernel and CPU fallback"
```

---

## Task 8: Detection Logic (`detect.py`)

**Files:**
- Create: `detect.py`
- Create: `tests/test_detect.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_detect.py`:

```python
import types
from unittest.mock import MagicMock, patch

import pytest

import detect


def _mock_subprocess_success():
    result = MagicMock()
    result.returncode = 0
    return result


def _mock_subprocess_fail():
    result = MagicMock()
    result.returncode = 1
    return result


def test_detect_returns_cuda_when_nvidia_smi_and_cupy_available():
    import backends.cuda as cuda_mod

    with patch("subprocess.run", return_value=_mock_subprocess_success()):
        with patch.dict("sys.modules", {"cupy": MagicMock()}):
            with patch("detect._try_cuda", return_value=cuda_mod):
                result = detect.detect_backend()
    assert result is cuda_mod


def test_detect_falls_through_to_cpu_when_no_gpu(capsys):
    with patch("detect._try_cuda", return_value=None):
        with patch("detect._try_rocm", return_value=None):
            with patch("detect._try_metal", return_value=None):
                result = detect.detect_backend()
    import backends.cpu as cpu_mod
    assert result is cpu_mod
    captured = capsys.readouterr()
    assert "CPU selected" in captured.out


def test_run_command_returns_true_on_zero_exit():
    with patch("subprocess.run", return_value=_mock_subprocess_success()):
        assert detect._run_command(["nvidia-smi"]) is True


def test_run_command_returns_false_on_nonzero_exit():
    with patch("subprocess.run", return_value=_mock_subprocess_fail()):
        assert detect._run_command(["nvidia-smi"]) is False


def test_run_command_returns_false_on_file_not_found():
    import subprocess
    with patch("subprocess.run", side_effect=FileNotFoundError):
        assert detect._run_command(["nvidia-smi"]) is False


def test_try_cuda_returns_none_when_nvidia_smi_absent():
    with patch("detect._run_command", return_value=False):
        result = detect._try_cuda()
    assert result is None


def test_try_rocm_returns_none_when_rocm_smi_absent():
    with patch("detect._run_command", return_value=False):
        result = detect._try_rocm()
    assert result is None


def test_try_metal_returns_none_on_non_darwin():
    with patch("platform.system", return_value="Windows"):
        result = detect._try_metal()
    assert result is None
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_detect.py -v
```

Expected: `ModuleNotFoundError: No module named 'detect'`

- [ ] **Step 3: Implement `detect.py`**

```python
import platform
import subprocess
import sys
import types


def _run_command(cmd: list[str]) -> bool:
    """Return True if the command exits with code 0."""
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=5)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired, PermissionError, OSError):
        return False


def _pip_install(package: str) -> bool:
    """Install a package via pip. Return True on success."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", package, "--quiet"],
            capture_output=True,
            timeout=180,
        )
        return result.returncode == 0
    except Exception:
        return False


def _try_cuda() -> types.ModuleType | None:
    """Probe for CUDA. Return cuda backend module if available, else None."""
    if not _run_command(["nvidia-smi"]):
        return None

    try:
        import cupy  # noqa: F401
    except ImportError:
        print("[detect] nvidia-smi found, cupy not installed — attempting install")
        if not _pip_install("cupy-cuda12x"):
            print("[detect] WARNING: cupy install failed, falling through")
            return None
        try:
            import cupy  # noqa: F401
        except ImportError:
            print("[detect] WARNING: cupy still unavailable after install, falling through")
            return None

    from backends import cuda

    print("[backend] CUDA selected: nvidia-smi found, cupy imported successfully")
    return cuda


def _try_rocm() -> types.ModuleType | None:
    """Probe for ROCm. Return rocm backend module if available, else None."""
    if not _run_command(["rocm-smi"]):
        return None

    # Try cupy ROCm build
    try:
        import cupy  # noqa: F401

        from backends import rocm

        print("[backend] ROCm selected: rocm-smi found, cupy ROCm available")
        return rocm
    except ImportError:
        pass

    if _pip_install("cupy-rocm-5-0"):
        try:
            import cupy  # noqa: F401

            from backends import rocm

            print("[backend] ROCm selected: rocm-smi found, cupy ROCm installed")
            return rocm
        except ImportError:
            pass

    # Fall back to pyopencl
    try:
        import pyopencl  # noqa: F401

        from backends import rocm

        print("[backend] ROCm selected: rocm-smi found, using pyopencl fallback")
        return rocm
    except ImportError:
        pass

    if _pip_install("pyopencl"):
        try:
            import pyopencl  # noqa: F401

            from backends import rocm

            print("[backend] ROCm selected: rocm-smi found, pyopencl installed")
            return rocm
        except ImportError:
            pass

    print("[detect] WARNING: rocm-smi found but no GPU library available, falling through")
    return None


def _try_metal() -> types.ModuleType | None:
    """Probe for Apple Silicon. Return metal or cpu backend module, or None."""
    if platform.system() != "Darwin":
        return None

    proc = platform.processor().lower()
    if "arm" not in proc and "apple" not in proc:
        return None

    try:
        import metalcompute  # noqa: F401

        from backends import metal

        print("[backend] Metal selected: Apple Silicon detected, metalcompute available")
        return metal
    except ImportError:
        pass

    if _pip_install("metalcompute"):
        try:
            import metalcompute  # noqa: F401

            from backends import metal

            print("[backend] Metal selected: Apple Silicon detected, metalcompute installed")
            return metal
        except ImportError:
            pass

    print("[detect] WARNING: Apple Silicon detected but metalcompute unavailable — using CPU")
    from backends import cpu

    print("[backend] CPU selected: Apple Silicon detected, metalcompute unavailable")
    return cpu


def detect_backend() -> types.ModuleType:
    """Probe hardware in priority order and return the best available backend module.

    Priority: CUDA > ROCm > Apple Metal > CPU.
    Prints one line describing the selected backend and why.
    pip installs required packages before returning.
    """
    backend = _try_cuda()
    if backend is not None:
        return backend

    backend = _try_rocm()
    if backend is not None:
        return backend

    backend = _try_metal()
    if backend is not None:
        return backend

    from backends import cpu

    print("[backend] CPU selected: no GPU hardware detected")
    return cpu
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_detect.py -v
```

Expected: All 8 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add detect.py tests/test_detect.py
git commit -m "feat: add hardware detection with CUDA/ROCm/Metal/CPU probing"
```

---

## Task 9: Main Entry Point (`main.py`)

**Files:**
- Create: `main.py`
- Create: `tests/test_main.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_main.py`:

```python
import math
from unittest.mock import MagicMock, patch

import pytest

import main as main_mod


def test_format_n_adds_commas():
    assert main_mod._format_n(1_000_000) == "1,000,000"


def test_format_n_small_number():
    assert main_mod._format_n(42) == "42"


def test_correct_digits_zero_when_far_off():
    assert main_mod._correct_digits(1.0) == 0


def test_correct_digits_nine_for_close_approx():
    approx = math.pi - 1e-9
    assert main_mod._correct_digits(approx) == 9


def test_correct_digits_capped_at_fifteen():
    assert main_mod._correct_digits(math.pi) == 15


def test_prompt_depth_returns_none_for_zero(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "0")
    result = main_mod._prompt_depth()
    assert result is None


def test_prompt_depth_returns_int_for_valid_input(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "1000000")
    result = main_mod._prompt_depth()
    assert result == 1_000_000


def test_prompt_depth_rejects_float_then_accepts_int(monkeypatch):
    responses = iter(["3.14", "1000"])
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    result = main_mod._prompt_depth()
    assert result == 1000


def test_prompt_depth_rejects_negative_then_accepts_int(monkeypatch):
    responses = iter(["-1", "500"])
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    result = main_mod._prompt_depth()
    assert result == 500


def test_prompt_depth_rejects_non_numeric_then_accepts(monkeypatch):
    responses = iter(["abc", "42"])
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    result = main_mod._prompt_depth()
    assert result == 42
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_main.py -v
```

Expected: `ModuleNotFoundError: No module named 'main'` or attribute errors.

- [ ] **Step 3: Implement `main.py`**

```python
import math
import multiprocessing
import sys
import time
import traceback

CORRECT_DIGITS_CAP = 15


def _format_n(n: int) -> str:
    """Format a large integer with comma separators."""
    return f"{n:,}"


def _correct_digits(computed: float) -> int:
    """Return the count of leading correct decimal digits vs math.pi."""
    error = abs(computed - math.pi)
    if error == 0.0:
        return CORRECT_DIGITS_CAP
    return min(CORRECT_DIGITS_CAP, max(0, math.floor(-math.log10(error))))


def _print_result(computed: float, elapsed: float) -> None:
    """Print the π approximation with accuracy and timing metrics."""
    digits = _correct_digits(computed)
    error = abs(computed - math.pi)
    print(f"\nπ ≈ {computed:.10f}  (computed)")
    print(f"π =  {math.pi:.10f}  (reference)")
    print(f"error:  {error:.2e}")
    print(f"correct digits: {digits}")
    print(f"elapsed: {elapsed:.3f}s")


def _prompt_depth() -> int | None:
    """Prompt the user for depth N.

    Returns None when the user enters 0 (exit signal).
    Re-prompts on invalid input (floats, negatives, non-numeric strings).
    Returns a positive int otherwise.
    """
    while True:
        raw = input("\nEnter depth N (0 to exit): ").strip()
        if raw == "0":
            return None
        if "." in raw:
            print(f"  Invalid input: enter an integer, not a float.")
            continue
        try:
            n = int(raw)
        except ValueError:
            print(f"  Invalid input '{raw}': enter a non-negative integer.")
            continue
        if n < 0:
            print(f"  Invalid input {n}: must be non-negative.")
            continue
        return n


def main() -> None:
    """Run the pi_calculator REPL: detect hardware, prompt for depth, print results."""
    import detect

    backend = detect.detect_backend()
    backend_name = backend.__name__.split(".")[-1].upper()

    while True:
        n = _prompt_depth()
        if n is None:
            print("Goodbye.")
            break

        from utils.chunker import get_chunks
        from utils.progress import ProgressTracker

        backend_key = backend.__name__.split(".")[-1]
        _, num_chunks = get_chunks(n, backend_key)
        tracker = ProgressTracker(num_chunks)

        print(f"\nComputing π to depth {_format_n(n)} on {backend_name}...")
        start = time.perf_counter()
        try:
            result = backend.compute(n, tracker)
        except Exception:
            traceback.print_exc()
            print(
                "\nFatal error in GPU backend — exiting. "
                "Address the above exception before retrying."
            )
            sys.exit(1)
        elapsed = time.perf_counter() - start

        _print_result(result, elapsed)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_main.py -v
```

Expected: All 10 tests PASS.

- [ ] **Step 5: Run full test suite**

```bash
pytest -v
```

Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add main REPL loop with input validation and accuracy metrics"
```

---

## Task 10: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README.md**

```markdown
# pi_calculator

Computes π using the [Leibniz formula](https://en.wikipedia.org/wiki/Leibniz_formula_for_%CF%80) in parallel across available hardware. Designed for benchmarking and accuracy exploration on consumer GPUs and CPUs.

## Formula

π/4 = 1 − 1/3 + 1/5 − 1/7 + ⋯ + (−1)^N / (2N+1)

**Depth N** means computing N+1 terms (k=0 through k=N). The series converges slowly — expect roughly one correct digit per power of 10 in N.

## Requirements

- Python 3.10+
- numpy (`pip install numpy`)
- Backend-specific packages are installed automatically at startup

## Usage

```bash
python main.py
```

On startup the application probes your hardware, installs any required packages, and enters a prompt loop:

```
[backend] CUDA selected: nvidia-smi found, cupy imported successfully

Enter depth N (0 to exit): 1000000000
Computing π to depth 1,000,000,000 on CUDA...
.......... done

π ≈ 3.1415926526  (computed)
π =  3.1415926536  (reference)
error:  1.0e-09
correct digits: 9
elapsed: 4.231s

Enter depth N (0 to exit): 0
Goodbye.
```

Enter `0` to exit.

## Backend Selection

Hardware is probed in this order:

| Priority | Backend | Requires |
|----------|---------|---------|
| 1 | CUDA (`backends/cuda.py`) | NVIDIA GPU + `nvidia-smi` |
| 2 | ROCm (`backends/rocm.py`) | AMD GPU + `rocm-smi`; uses cupy-ROCm then pyopencl |
| 3 | Metal (`backends/metal.py`) | Apple Silicon; uses `metalcompute`, falls back to CPU |
| 4 | CPU (`backends/cpu.py`) | Always available |

## Architecture

```
main.py          → detect.py → backend module
                            ↓
                   backends/{cpu,cuda,rocm,metal}.py
                            ↓
                   utils/chunker.py   (chunk sizing)
                   utils/progress.py  (dot progress)
```

Each backend exposes `compute(n, tracker) -> float`. The backend owns its chunk loop. `main.py` wraps the call and handles timing, accuracy reporting, and fatal error exit.

## Numeric Notes

- All arithmetic uses `float64` (64-bit double precision).
- Kahan compensated summation is used when combining chunk partial sums to reduce catastrophic cancellation.
- The Metal backend uses `float32` internally (Apple Silicon GPU limitation) with float64 upcast on the host.
- At very large N (> ~10^15), float64 precision limits mean no further improvement is possible.

## Running Tests

```bash
pip install pytest
pytest -v
```

GPU backend tests use mocked libraries and run without hardware.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README with usage, architecture, and numeric notes"
```

---

## Self-Review Checklist

**Spec coverage:**
- [x] Leibniz formula π/4 = Σ(−1)^k/(2k+1), depth N = N+1 terms — Task 4
- [x] detect.py probing order CUDA → ROCm → Metal → CPU — Task 8
- [x] pip installs at startup before prompts — Task 8
- [x] cpu.py: multiprocessing.Pool, one chunk per core — Task 4
- [x] cuda.py: cupy, VRAM-sized chunks — Task 5
- [x] rocm.py: cupy-ROCm then pyopencl fallback with OpenCL kernel — Task 6
- [x] metal.py: metalcompute with cpu.py fallback — Task 7
- [x] chunker.py: VRAM targeting 25%, CPU one-per-core — Task 3
- [x] progress.py: 10 dots, process/thread safe — Task 2
- [x] main.py: detect → loop → validate → compute → output — Task 9
- [x] Output: π value, error, correct digits, elapsed time — Task 9
- [x] GPU mid-calc exception → print traceback → sys.exit(1) — Task 9
- [x] Arbitrary-precision N (Python int) — all backends
- [x] Kahan summation when accumulating chunks — Tasks 4–7
- [x] Type hints on all functions — all tasks
- [x] Docstrings on all functions — all tasks
- [x] Named constants at top of each file — all tasks
- [x] README.md — Task 10
- [x] Windows/Linux/macOS compatible — multiprocessing.freeze_support() in Task 9

**Placeholder scan:** No TBDs or TODOs present.

**Type consistency:**
- `ProgressTracker` defined in Task 2, imported identically in Tasks 4–7 and 9. ✓
- `get_chunks(n, backend_type) -> tuple[int, int]` defined in Task 3, called identically in Tasks 4–7 and 9. ✓
- `compute(n: int, tracker: ProgressTracker) -> float` signature consistent across Tasks 4–7. ✓
- `_worker(start: int, end: int) -> float` in cpu.py tested and used consistently. ✓
