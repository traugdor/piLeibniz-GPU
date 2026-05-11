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


def _probe_opencl_amd() -> bool:
    """Return True if an AMD OpenCL platform is visible on this system."""
    try:
        import pyopencl as cl

        for plat in cl.get_platforms():
            name = plat.name.lower()
            if "amd" in name or "advanced micro devices" in name:
                return True
        return False
    except Exception:
        return False


def _try_rocm() -> types.ModuleType | None:
    """Probe for AMD GPU via ROCm (Linux) or OpenCL (Windows/cross-platform).

    Linux path: rocm-smi present → try cupy-ROCm, then pyopencl.
    Windows path: rocm-smi absent → try pyopencl and check for AMD platform.
    Returns rocm backend module if any AMD GPU is reachable, else None.
    """
    if _run_command(["rocm-smi"]):
        # Linux ROCm path: rocm-smi found, try cupy-ROCm first then pyopencl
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

    # Windows / non-ROCm AMD path: detect via OpenCL platform name
    try:
        import pyopencl  # noqa: F401
    except ImportError:
        _pip_install("pyopencl")

    if _probe_opencl_amd():
        from backends import rocm

        print("[backend] ROCm selected: AMD GPU detected via OpenCL (pyopencl path)")
        return rocm

    return None


def _try_metal() -> types.ModuleType | None:
    """Probe for Apple Silicon. Return metal or cpu backend module, or None."""
    if platform.system() != "Darwin":
        return None

    if "arm" not in platform.machine().lower():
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
