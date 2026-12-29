import numpy as np
import pytest

from pysrf import SRF, _bsum
from pysrf._steps import AdmmState

torch = pytest.importorskip("torch")

from pysrf import _cuda

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_coordinate_minima() -> None:
    rng = np.random.default_rng(42)
    initial = rng.random((6, 3))
    x = np.diag([0.0, 0.1, 1.0, 2.0, 5.0, 10.0])
    w = torch.tensor(initial, device=DEVICE)
    target = torch.tensor(x, device=DEVICE)
    gram = w.T @ w
    gradient = w @ gram - target @ w
    proposal = _cuda.coordinate_minima(w, gram, target.diagonal(), gradient)
    # The first cyclic update sees the same W as the parallel proposals.
    for i, j in np.ndindex(initial.shape):
        rows = np.roll(np.arange(len(x)), -i)
        start = np.roll(initial[rows], -j, axis=1)
        expected = _bsum.update_w(x[np.ix_(rows, rows)], start, max_iter=1)
        assert proposal[i, j].item() == pytest.approx(expected[0, 0], abs=1e-10)


@pytest.mark.parametrize("density", [0.05, 0.9])
@pytest.mark.parametrize("rho", [0.5, 3.0])
def test_admm_steps(density: float, rho: float) -> None:
    rng = np.random.default_rng(42)
    observed = np.triu(rng.random((32, 32)) < density)
    observed |= observed.T
    observed[0, 0] = observed[0, 1] = observed[1, 0] = True
    x = rng.random(observed.shape)
    x = np.where(observed, x + x.T, 0)
    x[0, 1] = x[1, 0] = 0
    initial = rng.random((len(x), 4))
    state = AdmmState(x, observed, initial, None, compiled=False)
    w = torch.tensor(initial, device=DEVICE)
    steps = _cuda.missing_steps(x, observed, w, rho, 5)
    for _ in range(4):
        target = torch.tensor(state.target, device=DEVICE)
        expected = _cuda.update_w(w, torch.zeros_like(w), target, target.diagonal(), 5)
        w, step = next(steps)
        torch.testing.assert_close(w, expected, rtol=1e-9, atol=1e-10)
        reference = _bsum.admm_step_(state, w.cpu().numpy(), rho)
        np.testing.assert_allclose(step, reference, rtol=1e-10, atol=1e-10)


def test_line_minimum() -> None:
    rng = np.random.default_rng(7)
    w = torch.tensor(rng.random((12, 4)), device=DEVICE)
    target = torch.tensor(rng.random((12, 12)), device=DEVICE)
    target = target + target.T
    gram = w.T @ w
    gradient = w @ gram - target @ w
    proposal = _cuda.coordinate_minima(w, gram, target.diagonal(), gradient)
    direction = proposal - w
    gamma = _cuda.step_size(w, gram, gradient, direction, target @ direction)
    result = w + gamma * direction
    assert 0 <= gamma <= 1 and result.min() >= 0
    grid = torch.linspace(0, 1, 101, device=DEVICE, dtype=w.dtype)
    trial = w + grid[:, None, None] * direction
    losses = (trial @ trial.mT - target).square().sum((1, 2))
    assert (result @ result.T - target).square().sum() <= losses.min() + 1e-10


def test_relative_stopping() -> None:
    rng = np.random.default_rng(7)
    w = torch.tensor(rng.random((12, 4)), device=DEVICE)
    target = torch.eye(len(w), dtype=w.dtype, device=DEVICE)
    args = (w, torch.zeros_like(w), target, target.diagonal())
    two = _cuda.update_w(*args, 2, 0)
    three = _cuda.update_w(*args, 3, 0)
    assert not torch.allclose(two, three)
    gram = two.T @ two
    gradient = two @ gram - target @ two
    proposal = _cuda.coordinate_minima(two, gram, target.diagonal(), gradient)
    gap = float((proposal - two).abs().amax() / two.amax())
    for scale in (0.01, 1, 100):
        m = target * scale**2
        scaled = (w * scale, torch.zeros_like(w), m, m.diagonal())
        torch.testing.assert_close(_cuda.update_w(*scaled, 3, gap * 1.01), two * scale)
        torch.testing.assert_close(
            _cuda.update_w(*scaled, 3, gap * 0.99), three * scale
        )


@pytest.mark.parametrize("limit", [None, 10])
def test_cuda_fit(limit: int | None) -> None:
    x = np.ones((16, 16))
    np.fill_diagonal(x, np.nan)
    model = SRF(rank=1, max_inner=limit, random_state=0).set_params(device="cuda")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            model.fit(x)
        return
    w = model.fit_transform(x)
    assert model.max_inner_ == (120 if limit is None else limit)
    assert isinstance(w, np.ndarray) and model.components_ is w
    assert model.history_["converged"][-1]
    np.testing.assert_allclose(w @ w.T, 1, atol=0.005)
