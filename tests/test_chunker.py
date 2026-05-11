import math
from unittest.mock import MagicMock, patch

import pytest

from utils.chunker import BYTES_PER_FLOAT64, BYTES_PER_FLOAT32, MIN_CHUNK_SIZE, VRAM_TARGET_FRACTION, get_chunks


def test_rocm_chunk_size_targets_vram_fraction():
    mock_cupy = MagicMock()
    free_bytes = 4 * 1024 ** 3  # 4 GB
    mock_cupy.cuda.Device.return_value.mem_info = (free_bytes, 8 * 1024 ** 3)
    with patch.dict("sys.modules", {"cupy": mock_cupy}):
        chunk_size, _ = get_chunks(10 ** 9, "rocm")
    expected = int(free_bytes * VRAM_TARGET_FRACTION / BYTES_PER_FLOAT64)
    assert chunk_size == expected


def test_metal_chunk_size_targets_working_set_fraction():
    mock_mc = MagicMock()
    free_bytes = 6 * 1024 ** 3  # 6 GB
    mock_mc.Device.return_value.recommended_max_working_set_size = free_bytes
    with patch.dict("sys.modules", {"metalcompute": mock_mc}):
        chunk_size, _ = get_chunks(10 ** 9, "metal")
    expected = int(free_bytes * VRAM_TARGET_FRACTION / BYTES_PER_FLOAT32)
    assert chunk_size == expected


def test_unknown_backend_type_raises_value_error():
    with pytest.raises(ValueError, match="Unknown backend_type"):
        get_chunks(1000, "tpu")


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
