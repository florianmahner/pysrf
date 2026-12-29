# BSUM updates

PySRF uses one block successive upper-bound minimization (BSUM) sweep
for complete and partially observed similarity matrices. The compiled
extension and the Python reference both expose `update_w`. The reference
forms the full target so the two implementations can be checked independently.

## Updating the factors

Each coordinate update minimizes the quartic surrogate from
[Shi et al., equation 11](https://arxiv.org/abs/1608.02649).
After each coordinate changes, the solver updates the row norm and
the Gram matrix. A sweep stops early when the largest coordinate change
falls below `INNER_TOL`.

The compiled solver computes each row of the target times the current
factors in one of two ways.

- **Dense target.** Compute the product with BLAS, apply preceding row
  changes within each block, then update the remaining rows together.
- **Factored target.** For symmetric, unbounded fits with at most a quarter
  of entries observed, store the previous factors and the correction on
  observed entries. Update the product of the previous factors transposed
  and the current factors after every row.

Both calculations use the latest factors in the same row order. Floating-point
summation order can affect the last digits.

## Checking the solver

Run `python -m pytest tests/test_bsum.py tests/test_admm.py` with the extension
installed. The tests compare sweeps against the Python reference, check the
residual against a full reconstruction, and compare the ADMM statistics
and stopping decisions with dense fits.

Run `python benchmarks/bench_bsum.py` with the compiled extension to time dense
block sizes. The script writes CSV to standard output. The largest matrix
has 20,000 rows and requires about 3.2 GB for its entries alone.
