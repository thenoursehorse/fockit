# Tips

## Memory

- Always give `build_basis` a sum over single modes, such as $\hat{N}$ or
  $\hat{S}^z$, in `diagonal_symmetries`. It builds only that sector. Other
  operators and `predicate_function` filter afterwards, so without one every
  product state is built first. fockit warns when that is large.
- `eigh_full` is dense. Beyond a few thousand states use `groundstate` or
  `eigenstates`.
- Each symmetry divides the dimension by roughly its order. Add them all.

## Round-off

Float coefficients that should cancel leave terms of order $10^{-17}$ behind.
Before comparing with `zero()`, call `drop_zeros` with a tolerance suited to
your coefficients. `log=True` reports what it dropped.

## Mode labels

- Don't mix `bool` and `int` labels: `True == 1`.
- Labels are sorted within each space, and that order fixes the fermion
  signs and the columns of `basis.levels`. See `basis.modes`.

## Matrices

- `to_matrix` returns a real matrix when every element is real, complex
  otherwise.
- `to_matrix` rejects an operator that is not symmetric under the basis's
  permutation and on-site symmetries. Use `expand_state`, or pass `source` for
  operators that change sector.
- For Lindblad generators, transitions that leave the basis are dropped
  silently. Pick sectors the jumps preserve.

## Logging

fockit logs through `logging`. To see what it reports, e.g. from `drop_zeros`

```python
import logging

logging.basicConfig(level=logging.INFO)
```
