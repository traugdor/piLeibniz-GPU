import math
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _make_cupy_mock() -> ModuleType:
    """Return a mock cupy that delegates array ops to numpy."""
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
        with patch("backends.rocm.get_chunks", return_value=(5_000, 2)):
            result = rocm_mod.compute(10_000, tracker)
    assert abs(result - math.pi) < 1e-3


def test_compute_falls_back_to_opencl_when_cupy_missing():
    def fake_opencl_compute(n, tracker):
        tracker.tick()
        tracker.tick()
        tracker.done()
        return math.pi

    import backends.rocm as rocm_mod
    with patch.dict("sys.modules", {"cupy": None}):
        from importlib import reload
        reload(rocm_mod)
        # Patch _compute_opencl AFTER reload so it is not overwritten
        with patch.object(rocm_mod, "_compute_opencl", side_effect=fake_opencl_compute):
            tracker = MagicMock()
            result = rocm_mod.compute(10_000, tracker)
    assert result == math.pi


def test_compute_calls_done_once_via_cupy():
    cp_mock = _make_cupy_mock()
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        import backends.rocm as rocm_mod
        reload(rocm_mod)
        tracker = MagicMock()
        with patch("backends.rocm.get_chunks", return_value=(5_000, 2)):
            rocm_mod.compute(10_000, tracker)
    tracker.done.assert_called_once()


def test_compute_calls_tick_once_per_chunk_via_cupy():
    cp_mock = _make_cupy_mock()
    import backends.rocm as rocm_mod
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        reload(rocm_mod)
        tracker = MagicMock()
        with patch("backends.rocm.get_chunks", return_value=(5_000, 2)):
            rocm_mod.compute(10_000, tracker)
    assert tracker.tick.call_count == 2
