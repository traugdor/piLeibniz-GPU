import io
import sys
from unittest.mock import patch

import pytest

from utils.progress import PROGRESS_DOTS, ProgressTracker


def test_construction_does_not_print():
    output = io.StringIO()
    with patch("sys.stdout", new=output):
        ProgressTracker(10)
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


def test_single_chunk_prints_all_ten_dots_on_one_tick():
    """Single chunk: all 10 dots fire on the only tick."""
    tracker = ProgressTracker(1)
    output = io.StringIO()
    with patch("sys.stdout", new=output):
        tracker.tick()
    assert output.getvalue() == "." * 10
