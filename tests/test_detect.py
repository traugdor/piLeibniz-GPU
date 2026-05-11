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
    import sys
    from importlib import reload
    from unittest.mock import MagicMock

    cp_mock = MagicMock()
    with patch.dict(sys.modules, {"cupy": cp_mock}):
        import backends.cuda as cuda_mod
        reload(cuda_mod)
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
    with patch("subprocess.run", side_effect=FileNotFoundError):
        assert detect._run_command(["nvidia-smi"]) is False


def test_try_cuda_returns_none_when_nvidia_smi_absent():
    with patch("detect._run_command", return_value=False):
        result = detect._try_cuda()
    assert result is None


def test_try_rocm_returns_none_when_rocm_smi_absent_and_no_amd_opencl():
    with patch("detect._run_command", return_value=False):
        with patch("detect._probe_opencl_amd", return_value=False):
            result = detect._try_rocm()
    assert result is None


def test_try_rocm_returns_rocm_on_windows_via_opencl(capsys):
    import sys

    with patch("detect._run_command", return_value=False):
        with patch("detect._probe_opencl_amd", return_value=True):
            import backends.rocm as rocm_mod

            with patch.dict(sys.modules, {"backends.rocm": rocm_mod}):
                result = detect._try_rocm()
    assert result is not None
    captured = capsys.readouterr()
    assert "AMD GPU detected via OpenCL" in captured.out


def test_probe_opencl_amd_returns_true_for_amd_platform():
    cl_mock = MagicMock()
    amd_platform = MagicMock()
    amd_platform.name = "AMD Accelerated Parallel Processing"
    cl_mock.get_platforms.return_value = [amd_platform]
    with patch.dict(__import__("sys").modules, {"pyopencl": cl_mock}):
        import importlib

        importlib.reload(detect)
        result = detect._probe_opencl_amd()
    assert result is True


def test_probe_opencl_amd_returns_false_for_no_amd_platform():
    cl_mock = MagicMock()
    nvidia_platform = MagicMock()
    nvidia_platform.name = "NVIDIA CUDA"
    cl_mock.get_platforms.return_value = [nvidia_platform]
    with patch.dict(__import__("sys").modules, {"pyopencl": cl_mock}):
        import importlib

        importlib.reload(detect)
        result = detect._probe_opencl_amd()
    assert result is False


def test_probe_opencl_amd_returns_false_on_exception():
    with patch("builtins.__import__", side_effect=ImportError):
        pass
    cl_mock = MagicMock()
    cl_mock.get_platforms.side_effect = Exception("OpenCL error")
    with patch.dict(__import__("sys").modules, {"pyopencl": cl_mock}):
        import importlib

        importlib.reload(detect)
        result = detect._probe_opencl_amd()
    assert result is False


def test_try_metal_returns_none_on_non_darwin():
    with patch("platform.system", return_value="Windows"):
        result = detect._try_metal()
    assert result is None


def test_try_metal_returns_none_on_non_arm_darwin():
    with patch("platform.system", return_value="Darwin"):
        with patch("platform.machine", return_value="x86_64"):
            result = detect._try_metal()
    assert result is None
