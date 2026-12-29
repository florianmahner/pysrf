from collections.abc import Iterator

import numpy as np
import torch

from torch import Tensor

from ._bsum import INNER_TOL
from ._steps import AdmmStep


def coordinate_minima(
    w: Tensor, gram: Tensor, diagonal: Tensor, gradient: Tensor
) -> Tensor:
    # Shi et al. (2016), evaluated for all coordinates at the same W.
    square = w.square()
    p = (square.sum(1) - diagonal)[:, None] + gram.diagonal() - 2 * square
    p = p.clamp_min(0)
    q = (w * (p + square) - gradient).clamp_min(0)
    third = p / 3
    tiny = torch.finfo(w.dtype).tiny
    u = (q / 2 + (q.square() / 4 + third.pow(3)).sqrt()).pow(1 / 3)
    v = third / u.clamp_min(tiny)
    # Rationalize u - v to avoid cancellation when the root is small.
    return q / (u.square() + third + v.square()).clamp_min(tiny)


def step_size(
    w: Tensor, gram: Tensor, gradient: Tensor, direction: Tensor, md: Tensor
) -> float:
    cross = w.T @ direction
    change = direction.T @ direction
    quadratic = (gram * change + cross * (cross + cross.T)).sum()
    # Change in ||(W + tD)(W + tD)' - M||² / 4, in descending powers of t.
    coefficients = torch.stack(
        [
            change.square().sum() / 4,
            (cross * change).sum(),
            (quadratic - (direction * md).sum()) / 2,
            (direction * gradient).sum(),
        ]
    )
    polynomial = np.append(coefficients.cpu().numpy(), 0.0)
    roots = np.roots(np.polyder(polynomial))
    candidates = [0.0, 1.0, *(z.real for z in roots if z.imag == 0 and 0 < z.real < 1)]
    return float(candidates[np.argmin(np.polyval(polynomial, candidates))])


def update_w(
    w: Tensor,
    base: Tensor,
    target: Tensor,
    diagonal: Tensor,
    max_inner: int,
    tol: float = INNER_TOL,
) -> Tensor:
    # M = base @ base.T + target, with corrections only on observed entries.
    diagonal = base.square().sum(1) + diagonal
    mw = base @ (base.T @ w) + target @ w
    for sweep in range(max_inner):
        gram = w.T @ w
        gradient = w @ gram - mw
        direction = coordinate_minima(w, gram, diagonal, gradient) - w
        if sweep >= 2 and direction.abs().amax() <= tol * w.amax():
            break
        md = base @ (base.T @ direction) + target @ direction
        gamma = step_size(w, gram, gradient, direction, md)
        w = w + gamma * direction
        mw = mw + gamma * md
    return w


def _admm_step(
    w: Tensor,
    base: Tensor,
    x: Tensor,
    prediction: Tensor,
    previous: Tensor,
    old_dual: Tensor,
    correction: Tensor,
    rho: float,
) -> tuple[Tensor, AdmmStep]:
    # On observed entries V = X - Lambda. Elsewhere V = WW'.
    error = x - prediction
    dual = (old_dual + rho * error) / (1 + rho)
    residual = error - dual
    correction.copy_(residual + dual / rho)

    # Compute the full change in WW' from small Gram matrices.
    delta, mid = w - base, (w + base) * 0.5
    cross = delta.T @ mid
    change = 2 * ((delta.T @ delta) * (mid.T @ mid) + cross * cross.T).sum()
    norm = (w.T @ w).square().sum()
    dv, dy = old_dual - dual, prediction - previous
    fit = dual.square().sum()
    stats = torch.stack(
        [
            fit,
            residual.square().sum(),
            dual @ residual,
            error.square().sum(),
            x.square().sum(),
            (change + (dv - dy) @ (dv + dy)).clamp_min(0),
            (norm + residual @ (x - dual + prediction)).clamp_min(0),
            norm,
            fit,
        ]
    )
    return dual, AdmmStep(rho, *stats.tolist())


def _sparse_target(
    data: np.ndarray, observed: np.ndarray, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    rows, cols = observed.nonzero()
    indices = torch.as_tensor(np.stack((rows, cols)), device=device)
    values = torch.as_tensor(data[observed], device=device)
    target = torch.sparse_coo_tensor(
        indices, values, data.shape, is_coalesced=True
    ).to_sparse_csr()
    positions = torch.as_tensor(np.flatnonzero(rows == cols), device=device)
    items = torch.as_tensor(rows[rows == cols], device=device)
    return target, positions, items


def missing_steps(
    data: np.ndarray, observed: np.ndarray, w: Tensor, rho: float, max_inner: int
) -> Iterator[tuple[Tensor, AdmmStep]]:
    if np.count_nonzero(observed) <= data.size // 4:
        target, positions, items = _sparse_target(data, observed, w.device)
        correction = target.values()
        diagonal = w.new_zeros(len(w))
    else:
        target = torch.tensor(data, device=w.device).contiguous()
        correction = target.view(-1)
        missing = torch.as_tensor(~observed, device=w.device)
        diagonal = target.diagonal()
    x = correction.clone()
    base = torch.zeros_like(w)
    dual = previous = torch.zeros_like(x)
    while True:
        if target.is_sparse_csr:
            diagonal[items] = correction[positions]
        w = update_w(w, base, target, diagonal, max_inner)
        if target.is_sparse_csr:
            prediction = torch.sparse.sampled_addmm(target, w, w.T, beta=0).values()
        else:
            prediction = (w @ w.T).masked_fill_(missing, 0).flatten()
        dual, step = _admm_step(w, base, x, prediction, previous, dual, correction, rho)
        yield w, step
        base, previous = w, prediction
