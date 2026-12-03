---
file_format: mystnb
kernelspec:
  name: python3
---

# Use translation and point-group symmetries

A lattice symmetry is a relabelling of modes. Give it as a `dict` from old to
new label, with the eigenvalue to keep, in `permutation_symmetries`.

## Momentum on a chain

The eigenvalue of a translation by one site is $e^{iK}$, $K = 2\pi k / L$.
With spin, map every `(site, spin)` label

```{code-cell} ipython3
import numpy as np

from fockit.algebra import c, cdag, nc
from fockit.hilbert import FermionSpace, build_basis, to_matrix
from fockit.solve import groundstate

L, U = 6, 4.0
spins = ("up", "dn")
modes = [(i, s) for i in range(L) for s in spins]
H = -sum(
    cdag((i + 1) % L, s) * c(i, s) + cdag(i, s) * c((i + 1) % L, s)
    for i in range(L)
    for s in spins
)
H += U * sum(nc(i, "up") * nc(i, "dn") for i in range(L))
N = sum(nc(*m) for m in modes)
Sz = 0.5 * sum(nc(i, "up") - nc(i, "dn") for i in range(L))

shift = {(i, s): ((i + 1) % L, s) for i, s in modes}
for k in range(L):
    sector = build_basis(
        {FermionSpace(): modes},
        diagonal_symmetries={N: L, Sz: 0},
        permutation_symmetries=[(shift, np.exp(2j * np.pi * k / L))],
    )
    print(k, sector.dim, groundstate(to_matrix(H, sector))[0])
```

## Several particle types

One `dict` relabels the modes of every space, so electrons and phonons with the
same site labels translate together

```{code-cell} ipython3
from fockit.algebra import b, bdag
from fockit.hilbert import BosonSpace

holstein = -sum(cdag((i + 1) % L) * c(i) + cdag(i) * c((i + 1) % L) for i in range(L))
holstein += sum(bdag(i) * b(i) + nc(i) * (b(i) + bdag(i)) for i in range(L))

shift = {i: (i + 1) % L for i in range(L)}
basis = build_basis(
    {FermionSpace(): range(L), BosonSpace(n_max=2): range(L)},
    diagonal_symmetries={sum(nc(i) for i in range(L)): 1},
    permutation_symmetries=[(shift, 1)],
)
basis.dim
```

## Reflection

Add the reflection with eigenvalue $\pm 1$. It commutes with translations only
at $K = 0$ and $K = \pi$; other combinations raise an error

```{code-cell} ipython3
shift = {(i, s): ((i + 1) % L, s) for i, s in modes}
reflection = {(i, s): (L - 1 - i, s) for i, s in modes}

for parity in (1, -1):
    sector = build_basis(
        {FermionSpace(): modes},
        diagonal_symmetries={N: L, Sz: 0},
        permutation_symmetries=[(shift, 1), (reflection, parity)],
    )
    print(parity, sector.dim, groundstate(to_matrix(H, sector))[0])
```

## 2D lattices and point groups

Give one translation per direction, then rotations and mirrors. At $\Gamma$ on
the $4 \times 4$ square lattice

```{code-cell} ipython3
from fockit.algebra import sigma_x, sigma_y, sigma_z
from fockit.hilbert import PauliSpace

side = 4
sites = [(x, y) for x in range(side) for y in range(side)]
heisenberg = 0.25 * sum(
    f(x, y) * f((x + dx) % side, (y + dy) % side)
    for x, y in sites
    for dx, dy in ((1, 0), (0, 1))
    for f in (sigma_x, sigma_y, sigma_z)
)
Sz = 0.5 * sum(sigma_z(x, y) for x, y in sites)

shift_x = {(x, y): ((x + 1) % side, y) for x, y in sites}
shift_y = {(x, y): (x, (y + 1) % side) for x, y in sites}
rotation = {(x, y): (y, -x % side) for x, y in sites}
mirror = {(x, y): (-x % side, y) for x, y in sites}

symmetric = build_basis(
    {PauliSpace(): sites},
    diagonal_symmetries={Sz: 0},
    permutation_symmetries=[(shift_x, 1), (shift_y, 1), (rotation, 1), (mirror, 1)],
)
symmetric.dim, groundstate(to_matrix(heisenberg, symmetric))[0] / len(sites)
```

For momentum $(K_x, K_y)$ use eigenvalues $e^{iK_x}$ and $e^{iK_y}$, and keep
only the point-group elements that leave $(K_x, K_y)$ invariant.

:::{seealso}
[About symmetry sectors](../explanations/sectors.md) for which eigenvalues fit
together.
:::
