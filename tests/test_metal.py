import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _make_metalcompute_mock(chunk_size: int = 5_000) -> MagicMock:
    """Return a mock metalcompute module that simulates Leibniz kernel execution."""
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
        with patch("backends.metal.get_chunks", return_value=(5_000, 2)):
            result = metal_mod.compute(10_000, tracker)
    assert abs(result - math.pi) < 1e-2


def test_compute_falls_back_to_cpu_when_metalcompute_missing():
    import backends.metal as metal_mod
    with patch.dict("sys.modules", {"metalcompute": None}):
        from importlib import reload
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
        with patch("backends.metal.get_chunks", return_value=(5_000, 2)):
            metal_mod.compute(10_000, tracker)
    tracker.done.assert_called_once()


def test_compute_calls_tick_once_per_chunk():
    mc_mock = _make_metalcompute_mock()
    with patch.dict("sys.modules", {"metalcompute": mc_mock}):
        from importlib import reload
        import backends.metal as metal_mod
        reload(metal_mod)
        tracker = MagicMock()
        with patch("backends.metal.get_chunks", return_value=(5_000, 2)):
            metal_mod.compute(10_000, tracker)
    assert tracker.tick.call_count == 2
