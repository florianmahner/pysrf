import warnings
import importlib.util

from types import ModuleType
from pathlib import Path

import numpy as np
import pytest

from scipy.sparse import csr_matrix

from pysrf import _bsum
from helpers import make_bsum_data


@pytest.fixture(scope="module")
def reference() -> ModuleType:
    path = Path(_bsum.__file__).with_name("_bsum.py")
    spec = importlib.util.spec_from_file_location("pysrf._bsum_python", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(_bsum.BACKEND != "cython", reason="Requires compiled kernels")
@pytest.mark.parametrize("seed", [0, 42, 123, 456, 789])
@pytest.mark.parametrize("n,rank", [(3, 2), (20, 1), (50, 5), (100, 10), (200, 15)])
def test_sweep(reference: ModuleType, n: int, rank: int, seed: int) -> None:
    m, w = make_bsum_data(n, rank, seed)
    expected = reference.update_w(m, w, max_iter=1)
    for size in (0, 1, 10, 50, 100):
        result = _bsum.update_w(m, w, max_iter=1, block_size=size)
        np.testing.assert_allclose(result, expected, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("sweeps", [1, 10])
def test_factored_target(reference: ModuleType, sweeps: int) -> None:
    m, w = make_bsum_data(50, 5)
    previous = np.random.default_rng(42).random(w.shape)
    correction = csr_matrix(np.where(m > 0.75, m, 0))
    target = previous @ previous.T + correction.toarray()
    expected = reference.update_w(target, w, max_iter=sweeps)
    result = _bsum.update_w(correction, w, max_iter=sweeps, previous=previous)
    np.testing.assert_allclose(result, expected, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("seed", [0, 42, 123, 456, 789])
def test_reconstruction(reference: ModuleType, seed: int) -> None:
    m, w = make_bsum_data(50, 5, seed)
    original_m, original_w = m.copy(), w.copy()
    result = _bsum.update_w(m, w)
    expected = reference.update_w(m, w)
    np.testing.assert_array_equal(m, original_m)
    np.testing.assert_array_equal(w, original_w)
    assert result.shape == w.shape
    assert np.isfinite(result).all() and np.all(result >= 0)
    np.testing.assert_allclose(
        np.linalg.norm(m - result @ result.T),
        np.linalg.norm(m - expected @ expected.T),
        rtol=1e-2,
    )


@pytest.mark.parametrize("n,rank", [(10, 3), (50, 5), (100, 10)])
def test_residual(reference: ModuleType, n: int, rank: int) -> None:
    m, w = make_bsum_data(n, rank, seed=42)
    w = _bsum.update_w(m, w, max_iter=10)
    step = _bsum.bsum_step(m, w)
    prediction = w @ w.T
    assert step.rec_error >= 0 and step.relative_fit >= 0
    np.testing.assert_allclose(
        step.rec_error, np.linalg.norm(m - prediction), rtol=1e-10
    )
    np.testing.assert_allclose(
        np.sqrt(step.ss_wwt), np.linalg.norm(prediction), rtol=1e-10
    )
    np.testing.assert_array_equal(step, reference.bsum_step(m, w))
    np.testing.assert_array_equal(step, _bsum.bsum_step(m, w, step.ss_x))


def test_monotonicity(reference: ModuleType) -> None:
    m, initial = make_bsum_data(50, 5, seed=42)
    for solver in (reference, _bsum):
        w = initial.copy()
        errors = []
        for _ in range(20):
            w = solver.update_w(m, w, max_iter=1)
            errors.append(np.linalg.norm(m - w @ w.T))
        assert np.all(np.diff(errors) <= 1e-10)
