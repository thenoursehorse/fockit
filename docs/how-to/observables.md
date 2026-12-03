---
file_format: mystnb
kernelspec:
  name: python3
---

# Measure expectation values and correlations

The Heisenberg ring below is used throughout.

```{code-cell} ipython3
import numpy as np

from fockit.algebra import sigma_x, sigma_y, sigma_z
from fockit.hilbert import PauliSpace, build_basis, to_matrix
from fockit.solve import groundstate

L = 10
sites = range(L)
H = 0.25 * sum(
    f(i) * f((i + 1) % L) for i in sites for f in (sigma_x, sigma_y, sigma_z)
)
Sz = 0.5 * sum(sigma_z(i) for i in sites)
space = {PauliSpace(): sites}
```

## Symmetric operators

If the operator has the symmetries of the basis, build its matrix there

```{code-cell} ipython3
from fockit.hilbert import expectation

shift = {i: (i + 1) % L for i in sites}
symmetric = build_basis(
    space, diagonal_symmetries={Sz: 0}, permutation_symmetries=[(shift, 1)]
)
E0, psi = groundstate(to_matrix(H, symmetric))

staggered = 0.5 * sum((-1) ** i * sigma_z(i) for i in sites)
structure_factor = to_matrix(staggered * staggered, symmetric)
expectation(structure_factor, psi).real / L
```

## Other operators

$\hat{S}^z_0 \hat{S}^z_r$ breaks translation symmetry, so `to_matrix` rejects
it in `symmetric`. Expand the state into a basis without the permutation
symmetries, and measure there

```{code-cell} ipython3
from fockit.hilbert import expand_state

plain = build_basis(space, diagonal_symmetries={Sz: 0})
psi_plain = expand_state(psi, symmetric, plain)

[
    expectation(to_matrix(0.25 * sigma_z(0) * sigma_z(r), plain), psi_plain).real
    for r in sites
]
```

## Many states

`eigenstates` returns the lowest `k` states as columns. `matrix_elements` gives
$\langle m | \hat{O} | n \rangle$ between them

```{code-cell} ipython3
from fockit.hilbert import matrix_elements
from fockit.solve import eigenstates

energies, states = eigenstates(to_matrix(H, symmetric), k=4)
np.round(matrix_elements(structure_factor, states), 6)
```

## Product states

To prepare a product state, find its index from the level of each mode. Levels
follow `basis.modes`

```{code-cell} ipython3
from fockit.hilbert import state_index

neel_levels = [i % 2 for i in sites]
neel = np.zeros(plain.dim, dtype=complex)
neel[state_index(plain, neel_levels)] = 1
expectation(to_matrix(H, plain), neel).real
```
