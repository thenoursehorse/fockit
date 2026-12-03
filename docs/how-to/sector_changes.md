---
file_format: mystnb
kernelspec:
  name: python3
---

# Apply operators that change the sector

Spectral functions, photoemission weights and excitations need operators such
as $\hat{c}$ that take one sector to another. Pass both bases to `to_matrix`:
`source` for the columns, the first basis for the rows.

## Between particle numbers

```{code-cell} ipython3
import numpy as np

from fockit.algebra import c, cdag, nc
from fockit.hilbert import FermionSpace, build_basis, to_matrix
from fockit.solve import groundstate

L, V = 6, 2.0
H = -sum(cdag((i + 1) % L) * c(i) + cdag(i) * c((i + 1) % L) for i in range(L))
H += V * sum((nc(i) - 0.5) * (nc((i + 1) % L) - 0.5) for i in range(L))
N = sum(nc(i) for i in range(L))
space = {FermionSpace(): range(L)}

three = build_basis(space, diagonal_symmetries={N: 3})
two = build_basis(space, diagonal_symmetries={N: 2})
E0, psi = groundstate(to_matrix(H, three))

c0 = to_matrix(c(0), two, source=three)
removed = c0 @ psi
np.vdot(removed, removed).real
```

That is $\langle \hat{n}_0 \rangle = 1/2$.

## Between momentum sectors

$\hat{c}_0$ has no definite momentum. `symmetry_components` splits it into
parts that each lead to one sector, keyed by that sector's eigenvalues

```{code-cell} ipython3
from fockit.hilbert import symmetry_components

shift = {i: (i + 1) % L for i in range(L)}
source = build_basis(
    space, diagonal_symmetries={N: 3}, permutation_symmetries=[(shift, 1)]
)
E0, psi = groundstate(to_matrix(H, source))

for (eigenvalue,), part in symmetry_components(c(0), source).items():
    target = build_basis(
        space, diagonal_symmetries={N: 2}, permutation_symmetries=[(shift, eigenvalue)]
    )
    removed = to_matrix(part, target, source=source) @ psi
    k = round(np.angle(eigenvalue) * L / (2 * np.pi))
    print(k, np.vdot(removed, removed).real)
```

The weights add up to $\langle \hat{n}_0 \rangle$. For a Lehmann sum, diagonalize
each `target` and project `removed` onto its eigenstates.
