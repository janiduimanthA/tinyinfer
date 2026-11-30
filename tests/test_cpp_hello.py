"""Smoke tests: can Python load the C++ library and call it?"""
import numpy as np
import pytest

from cppengine import LIB_PATH, as_float_ptr, load_library

pytestmark = pytest.mark.skipif(not LIB_PATH.exists(), reason="C++ library not built")


def test_version():
    lib = load_library()
    assert lib.ti_version().decode().startswith("0.2")


def test_sum_matches_numpy():
    lib = load_library()
    x = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    assert abs(lib.ti_sum(as_float_ptr(x), x.size) - x.sum()) < 1e-3