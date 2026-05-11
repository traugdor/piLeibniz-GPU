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
    # Use 9e-10 so the true error is < 1e-9, guaranteeing floor gives 9 correct digits
    approx = math.pi - 9e-10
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
