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
    with patch("backends.cpu.get_chunks", return_value=(5_000, 2)):
        result = compute(10_000, tracker)
    assert tracker.tick.call_count == 2


def test_compute_calls_done_once():
    tracker = MagicMock()
    result = compute(100, tracker)
    tracker.done.assert_called_once()


def test_compute_returns_pi_approx():
    tracker = MagicMock()
    result = compute(1_000, tracker)
    # compute() already multiplies by 4 and returns the π approximation
    assert abs(result - math.pi) < 0.01
