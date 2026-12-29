from collections import deque
from unittest.mock import patch

import numpy as np
import pytest

from pysrf import SRF, _bsum
from pysrf.model import _initialize_w, _missing_steps
from pysrf._steps import PROGRESS_WINDOW, AdmmStep


@pytest.mark.skipif(_bsum.BACKEND != "cython", reason="Requires compiled kernels")
def test_diagonal_update() -> None:
    x = np.zeros((4, 4))
    x[0, 0] = 1.0
    w = np.zeros((4, 1))
    w[0, 0] = 0.125
    with patch.object(_bsum, "admm_step_", side_effect=AssertionError):
        weights, _ = next(_missing_steps(x, x > 0, w, 1.5, None, 1))
    assert weights[0, 0] == pytest.approx(0.5)


@pytest.mark.skipif(_bsum.BACKEND != "cython", reason="Requires compiled kernels")
@pytest.mark.parametrize("rho", [0.5, 1.0, 3.0])
@pytest.mark.parametrize("diagonal", [False, True])
def test_admm_steps(rho: float, diagonal: bool) -> None:
    rng = np.random.default_rng(42)
    x = np.triu(rng.uniform(-0.2, 1.0, (40, 40)), 1)
    observed = np.triu(rng.random(x.shape) < 0.12, 1)
    x += x.T
    observed |= observed.T
    observed[0, 1] = observed[1, 0] = True
    x[0, 1] = x[1, 0] = 0.0
    np.fill_diagonal(observed, diagonal)
    np.fill_diagonal(x, 1.0)
    x[~observed] = 0.0
    w = _initialize_w(x, rank=3, random_state=0)
    steps = _missing_steps(x, observed, w, rho, None, 10)
    dense = _missing_steps(x, observed, w, rho, (-np.inf, np.inf), 10)
    recent: deque[tuple[AdmmStep, AdmmStep]] = deque(maxlen=PROGRESS_WINDOW)
    for _ in range(500):
        weights, step = next(steps)
        expected, reference = next(dense)
        np.testing.assert_allclose(weights, expected, atol=1e-10, rtol=1e-9)
        np.testing.assert_allclose(step, reference, atol=1e-10, rtol=1e-9)
        earlier, baseline = recent[0] if recent else (None, None)
        stop = reference.converged(baseline, 1e-3)
        assert step.converged(earlier, 1e-3) == stop
        if stop:
            return
        recent.append((step, reference))
    pytest.fail("Reference fit did not converge")


@pytest.mark.parametrize("missing", [np.nan, -1.0])
def test_observed_zeros(missing: float) -> None:
    x = np.full((16, 16), missing)
    x[0, 1] = x[1, 0] = 1.0
    x[0, 2] = x[2, 0] = 0.0
    x[1, 2] = x[2, 1] = 0.5
    model = SRF(rank=2, random_state=42, missing_values=missing)
    dense = SRF(**model.get_params()).set_params(bounds=(-np.inf, np.inf))
    model.fit(x)
    dense.fit(x)
    assert model.n_iter_ == dense.n_iter_
    np.testing.assert_allclose(model.w_, dense.w_, atol=1e-10, rtol=1e-9)
    for name in model.history_:
        np.testing.assert_allclose(
            model.history_[name], dense.history_[name], atol=1e-10, rtol=1e-9
        )
