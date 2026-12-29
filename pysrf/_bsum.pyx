# distutils: language = c
# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False, language_level=3
# distutils: define_macros=NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION

# Cython implementation of the block successive upper bound minimization
# algorithm for symmetric nonnegative matrix factorization.
# See Shi et al. (2016) for more details.
# Reference: Shi et al. (2016) "Inexact Block Coordinate Descent Methods For
# Symmetric Nonnegative Matrix Factorization".
# Link: https://arxiv.org/abs/1608.02649
#
# The update_w solver calls the factorization target `m` to match the
# notation of the original derivations in the paper.

import numpy as np
cimport numpy as np
cimport cython

from ._steps import AdmmState, AdmmStep, BsumStep
from libc.math cimport fabs, sqrt, cbrt
from cython.parallel cimport prange
from scipy.sparse import csr_matrix
from scipy.linalg.cython_blas cimport ddot, daxpy, dgemm

np.import_array()

BACKEND = "cython"

# Element-change threshold at which a W sweep stops early (Lin, 2007)
INNER_TOL = 1e-6


def bsum_step(x: np.ndarray, w: np.ndarray,
              ss_x: float | np.float64 | None = None) -> BsumStep:
    """Measure the fit of WW' to x without forming the n x n product.

    ss_x is <X, X>, constant across iterations; pass it to skip the
    full-matrix reduction.
    """
    if ss_x is None:
        ss_x = np.einsum("ij,ij->", x, x)
    xw = x @ w
    wtw = w.T @ w
    return BsumStep(
        ss_x=ss_x,
        ss_xw=np.einsum("ij,ij->", xw, w),
        ss_wwt=np.einsum("ij,ij->", wtw, wtw),
    )


cdef inline double _quartic_root(double a, double b, double c, double d) nogil:
    """Solve cubic resolvent of the quartic subproblem (Shi et al. 2016, Eq. 11)."""
    cdef double bb  = b * b
    cdef double a2  = a * a
    cdef double p   = (3.0 * a * c - bb) / (3.0 * a2)
    cdef double q   = (9.0 * a * b * c - 27.0 * a2 * d - 2.0 * b * bb) / (27.0 * a2 * a)
    cdef double root, delta, tmp

    if c > bb / (3.0 * a):
        delta = sqrt(q * q * 0.25 + p * p * p / 27.0)
        root  = cbrt(q * 0.5 - delta) + cbrt(q * 0.5 + delta)
    else:
        tmp   = b * bb / (27.0 * a2 * a) - d / a
        root  = cbrt(tmp)

    return 0.0 if root < 0.0 else root


cdef inline double _update_row(int r, double* row, double* mw, double* gram,
                               double* norm, double diagonal,
                               double* change) noexcept nogil:
    cdef int j, k, one = 1
    cdef double* g
    cdef double old, new, delta, c, d, largest = 0.0
    for j in range(r):
        g = gram + j * r
        old = row[j]
        c = 4.0 * (norm[0] - diagonal + g[j] + old * old)
        d = 4.0 * (ddot(&r, row, &one, g, &one) - mw[j])
        new = _quartic_root(4.0, 12.0 * old, c, d)
        delta = new - old
        change[j] = delta
        if delta == 0.0:
            continue
        largest = max(largest, fabs(delta))
        norm[0] += new * new - old * old
        daxpy(&r, &delta, row, &one, g, &one)
        for k in range(r):
            gram[k * r + j] += delta * row[k]
        g[j] += delta * delta
        row[j] = new
    return largest


cdef inline void _add(int r, double scale, double* src, double* dest) noexcept nogil:
    cdef int j
    for j in range(r):
        dest[j] += scale * src[j]


@cython.boundscheck(True)
def update_w(m: np.ndarray | csr_matrix, w0: np.ndarray, int max_iter=100,
             int block_size=0, previous: np.ndarray | None = None) -> np.ndarray:
    weights = w0.copy()
    cdef double[:, ::1] w = weights
    cdef int n = w.shape[0], r = w.shape[1]
    cdef double[:, ::1] gram = weights.T @ weights
    cdef double[::1] norm = np.einsum("ij,ij->i", weights, weights)
    cdef const double[:] diagonal
    cdef const double[::1] correction
    cdef double[:, ::1] dense, u
    cdef const int[::1] indptr, indices
    cdef double[:, ::1] cross, mw, change
    cdef bint factored = previous is not None
    cdef int i, j, k, it, start, end, remaining, one = 1
    cdef double largest, step, tol = INNER_TOL, alpha = 1.0, beta = 0.0
    cdef char trans = b'N'

    if m.shape != (n, n) or n < 1 or r < 1:
        raise ValueError("Incompatible target and factor dimensions")
    if factored:
        u = previous
        if u.shape[0] != n or u.shape[1] != r or not isinstance(m, csr_matrix):
            raise ValueError("Incompatible target and factor dimensions")
        indptr, indices, correction = m.indptr, m.indices, m.data
        diagonal = np.einsum("ij,ij->i", previous, previous) + m.diagonal()
        cross = previous.T @ weights
        block_size = n
    else:
        dense = m
        diagonal = m.diagonal()
        if block_size <= 0:
            block_size = min(50, max(1, n // 10))

    mw = np.empty((n, r))
    change = np.empty((block_size, r))
    for it in range(max_iter):
        largest = 0.0
        if not factored:
            # BLAS sees row-major MW as (MW).T = W.T @ M.T.
            dgemm(&trans, &trans, &r, &n, &n, &alpha, &w[0, 0], &r,
                  &dense[0, 0], &n, &beta, &mw[0, 0], &r)

        start = 0
        for i in range(n):
            if factored:
                # M = U @ U.T + correction, with U fixed for this W subproblem.
                for j in range(r):
                    mw[i, j] = 0.0
                for j in range(r):
                    _add(r, u[i, j], &cross[j, 0], &mw[i, 0])
                for k in range(indptr[i], indptr[i + 1]):
                    _add(r, correction[k], &w[indices[k], 0], &mw[i, 0])
            else:
                # Apply earlier row changes in this block before updating row i.
                for k in range(start, i):
                    daxpy(&r, &dense[i, k], &change[k - start, 0], &one,
                          &mw[i, 0], &one)

            step = _update_row(r, &w[i, 0], &mw[i, 0], &gram[0, 0],
                               &norm[i], diagonal[i], &change[i - start, 0])
            largest = max(largest, step)
            if factored:
                # Keep U.T @ W current for the next row.
                for j in range(r):
                    _add(r, u[i, j], &change[i - start, 0], &cross[j, 0])
            elif i + 1 == start + block_size and i + 1 < n:
                # Apply the whole block of changes to the remaining rows of MW.
                end = i + 1
                remaining = n - end
                dgemm(&trans, &trans, &r, &remaining, &block_size, &alpha,
                      &change[0, 0], &r, &dense[end, start], &n,
                      &alpha, &mw[end, 0], &r)
                start = end
        if largest < tol:
            break
    return weights


cdef double _gram_change(np.ndarray previous, np.ndarray w):
    # WW.T - UU.T = delta @ midpoint.T + midpoint @ delta.T.
    delta = w - previous
    midpoint = (w + previous) * 0.5
    cross = delta.T @ midpoint
    return 2.0 * (np.vdot(delta.T @ delta, midpoint.T @ midpoint)
                  + np.vdot(cross, cross.T))


@cython.boundscheck(True)
cdef object _update_observed(object state, np.ndarray w, double rho):
    target = state.target
    cdef const double[::1] x = state.x
    cdef double[::1] lam = state.lam
    cdef double[::1] x_hat = state.x_hat
    cdef const int[::1] indptr = target.indptr
    cdef const int[::1] indices = target.indices
    cdef double[::1] correction = target.data
    cdef double[:, ::1] weights = w
    cdef int i, j, k, n = weights.shape[0], r = weights.shape[1], one = 1
    cdef double prediction, error, dual, residual, dv, dy
    cdef double data_fit = 0, primal = 0, lagrangian = 0, reconstruction = 0
    cdef double dual_step = 0, norm_v = 0, ss_x = 0
    gram = w.T @ w
    cdef double norm_x_hat = np.vdot(gram, gram)

    if r < 1 or target.shape != (n, n) or target.format != "csr":
        raise ValueError("Incompatible target and factor dimensions")

    for i in range(n):
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            prediction = ddot(&r, &weights[i, 0], &one, &weights[j, 0], &one)
            error = x[k] - prediction
            dual = (lam[k] + rho * error) / (1.0 + rho)
            residual = error - dual
            correction[k] = residual + dual / rho
            # On observed entries V = X - Lambda. Elsewhere V = WW.T.
            dv = lam[k] - dual
            dy = prediction - x_hat[k]
            dual_step += (dv - dy) * (dv + dy)
            norm_v += residual * (x[k] - dual + prediction)
            data_fit += dual * dual
            ss_x += x[k] * x[k]
            primal += residual * residual
            lagrangian += dual * residual
            reconstruction += error * error
            lam[k] = dual
            x_hat[k] = prediction

    return AdmmStep(
        rho=rho,
        data_fit=data_fit,
        primal=primal,
        lagrangian=lagrangian,
        reconstruction=reconstruction,
        ss_x=ss_x,
        dual_step=max(0.0, _gram_change(state.previous, w) + dual_step),
        v=max(0.0, norm_x_hat + norm_v),
        x_hat=norm_x_hat,
        lam=data_fit,
    )


# ---------------------------------------------------------------------------
# ADMM iteration update (missing-data path)
# ---------------------------------------------------------------------------

def admm_step_(state: AdmmState, w: np.ndarray, double rho) -> AdmmStep:
    if state.previous is not None:
        step = _update_observed(state, w, rho)
        state.previous = w
        return step

    np.dot(w, w.T, out=state.x_hat)
    bound_min, bound_max = state.bounds
    cdef double[:, ::1] x = state.x
    cdef unsigned char[:, ::1] obs = state.observed.view(np.uint8)
    cdef double[:, ::1] x_hat = state.x_hat
    cdef double[:, ::1] v = state.v
    cdef double[:, ::1] lam = state.lam
    cdef double[:, ::1] target = state.target
    cdef bint use_min = bound_min is not None
    cdef bint use_max = bound_max is not None
    cdef double bmin = bound_min if use_min else 0.0
    cdef double bmax = bound_max if use_max else 0.0

    cdef Py_ssize_t n = x.shape[0]
    cdef Py_ssize_t i, j

    cdef double data_fit = 0.0
    cdef double primal = 0.0
    cdef double lagrangian = 0.0
    cdef double reconstruction = 0.0
    cdef double dual_step = 0.0
    cdef double norm_v_sq = 0.0
    cdef double norm_x_hat_sq = 0.0
    cdef double norm_lam_sq = 0.0
    cdef double norm_x_sq = 0.0

    cdef double denom = 1.0 + rho
    cdef double xh_ij, xh_ji, raw_ij, raw_ji, v_new
    cdef double prim_ij, prim_ji, lam_ij, lam_ji, d

    for i in prange(n, nogil=True, schedule='guided'):
        # --- diagonal element (symmetrization is a no-op there) ---
        xh_ij = x_hat[i, i]
        if obs[i, i]:
            raw_ij = ((x[i, i] + rho * xh_ij) - lam[i, i]) / denom
        else:
            raw_ij = lam[i, i] / (-rho) + xh_ij
        if use_min and raw_ij < bmin:
            raw_ij = bmin
        if use_max and raw_ij > bmax:
            raw_ij = bmax
        v_new = raw_ij

        d = v_new - v[i, i]
        dual_step += d * d
        v[i, i] = v_new

        prim_ij = v_new - xh_ij
        primal += prim_ij * prim_ij
        lam_ij = lam[i, i] + rho * prim_ij
        lam[i, i] = lam_ij
        lagrangian += lam_ij * prim_ij

        if obs[i, i]:
            d = x[i, i] - v_new
            data_fit += d * d
            d = x[i, i] - xh_ij
            reconstruction += d * d
            norm_x_sq += x[i, i] * x[i, i]

        norm_v_sq += v_new * v_new
        norm_x_hat_sq += xh_ij * xh_ij
        norm_lam_sq += lam_ij * lam_ij
        target[i, i] = lam_ij / rho + v_new

        # --- strict upper triangle, mirrored to the lower ---
        for j in range(i + 1, n):
            xh_ij = x_hat[i, j]
            xh_ji = x_hat[j, i]

            if obs[i, j]:
                raw_ij = ((x[i, j] + rho * xh_ij) - lam[i, j]) / denom
                raw_ji = ((x[j, i] + rho * xh_ji) - lam[j, i]) / denom
            else:
                raw_ij = lam[i, j] / (-rho) + xh_ij
                raw_ji = lam[j, i] / (-rho) + xh_ji

            if use_min:
                if raw_ij < bmin:
                    raw_ij = bmin
                if raw_ji < bmin:
                    raw_ji = bmin
            if use_max:
                if raw_ij > bmax:
                    raw_ij = bmax
                if raw_ji > bmax:
                    raw_ji = bmax

            v_new = 0.5 * (raw_ij + raw_ji)

            d = v_new - v[i, j]
            dual_step += d * d
            d = v_new - v[j, i]
            dual_step += d * d
            v[i, j] = v_new
            v[j, i] = v_new

            prim_ij = v_new - xh_ij
            prim_ji = v_new - xh_ji
            primal += prim_ij * prim_ij + prim_ji * prim_ji

            lam_ij = lam[i, j] + rho * prim_ij
            lam_ji = lam[j, i] + rho * prim_ji
            lam[i, j] = lam_ij
            lam[j, i] = lam_ji
            lagrangian += lam_ij * prim_ij + lam_ji * prim_ji

            if obs[i, j]:
                d = x[i, j] - v_new
                data_fit += d * d
                d = x[j, i] - v_new
                data_fit += d * d
                d = x[i, j] - xh_ij
                reconstruction += d * d
                d = x[j, i] - xh_ji
                reconstruction += d * d
                norm_x_sq += x[i, j] * x[i, j] + x[j, i] * x[j, i]

            norm_v_sq += 2.0 * (v_new * v_new)
            norm_x_hat_sq += xh_ij * xh_ij + xh_ji * xh_ji
            norm_lam_sq += lam_ij * lam_ij + lam_ji * lam_ji

            target[i, j] = lam_ij / rho + v_new
            target[j, i] = lam_ji / rho + v_new

    return AdmmStep(
        rho=rho,
        data_fit=data_fit,
        primal=primal,
        lagrangian=lagrangian,
        reconstruction=reconstruction,
        ss_x=norm_x_sq,
        dual_step=dual_step,
        v=norm_v_sq,
        x_hat=norm_x_hat_sq,
        lam=norm_lam_sq,
    )
