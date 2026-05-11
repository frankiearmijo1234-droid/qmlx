"""Tests for backend selection logic."""

import os
import numpy as np

from qmlx import backend


def test_backend_name_is_valid():
    assert backend.name() in ("mlx", "numpy")


def test_to_numpy_roundtrip():
    arr = backend.array([1.0, 2.0, 3.0])
    np_arr = backend.to_numpy(arr)
    assert isinstance(np_arr, np.ndarray)
    np.testing.assert_allclose(np_arr, [1.0, 2.0, 3.0])


def test_zeros_shape():
    arr = backend.zeros((4,))
    np_arr = backend.to_numpy(arr)
    assert np_arr.shape == (4,)
    np.testing.assert_allclose(np_arr, [0, 0, 0, 0])
