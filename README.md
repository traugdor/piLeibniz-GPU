# pi_calculator

Computes π using the Leibniz formula in parallel across available hardware. Designed for benchmarking and accuracy exploration on consumer GPUs and CPUs.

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
| 3 | Metal (`backends/metal.py`) | Apple Silicon Mac; uses `metalcompute`, falls back to CPU |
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

- All arithmetic uses `float64` (64-bit double precision), except the Metal backend which uses `float32` on the GPU with `float64` upcast on the host.
- Kahan compensated summation is used when combining chunk partial sums to reduce catastrophic cancellation.
- `correct digits` is computed as `floor(-log10(|computed - π|))`, capped at 15 (float64 precision limit).
- At very large N (> ~10^15), float64 precision limits mean no further improvement is possible regardless of N.

## Running Tests

```bash
pip install pytest
pytest -v
```

GPU backend tests use mocked libraries and run without hardware.
