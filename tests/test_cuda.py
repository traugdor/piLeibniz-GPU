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
        with patch("backends.cuda.get_chunks", return_value=(5_000, 2)):
            result = cuda_mod.compute(10_000, tracker)
    assert abs(result - math.pi) < 1e-3


def test_compute_calls_tick_once_per_chunk():
    cp_mock = _make_cupy_mock()
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        import backends.cuda as cuda_mod
        reload(cuda_mod)
        tracker = MagicMock()
        with patch("backends.cuda.get_chunks", return_value=(5_000, 2)):
            cuda_mod.compute(10_000, tracker)
    assert tracker.tick.call_count == 2


def test_compute_calls_done_once():
    cp_mock = _make_cupy_mock()
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        import backends.cuda as cuda_mod
        reload(cuda_mod)
        tracker = MagicMock()
        with patch("backends.cuda.get_chunks", return_value=(5_000, 2)):
            cuda_mod.compute(10_000, tracker)
    tracker.done.assert_called_once()


def test_float_dtype_constant_is_float64():
    cp_mock = _make_cupy_mock()
    with patch.dict("sys.modules", {"cupy": cp_mock}):
        from importlib import reload
        import backends.cuda as cuda_mod
        reload(cuda_mod)
    assert cuda_mod.FLOAT_DTYPE == np.float64
