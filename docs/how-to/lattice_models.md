---
file_format: mystnb
kernelspec:
  name: python3
---

# Write a lattice Hamiltonian

## Label modes

A mode label is any combination of `int`, `float`, `str`, `None`, an `Enum`, a
frozen `dataclass`, or a tuple of these. Pass several labels and they become a
tuple: `cdag(0, "up")` is the mode `(0, "up")`

```{code-cell} ipython3
from dataclasses import dataclass
from enum import Enum

from fockit.algebra import c, cdag


class Orbital(Enum):
    DXY = 0
    DXZ = 1


@dataclass(frozen=True)
class Site:
    x: int
    y: int


cdag(Site(0, 1), Orbital.DXY, "up") * c(Site(1, 1), Orbital.DXZ, "up")
```

:::{warning}
`True == 1` in Python, so `bool` and `int` labels collide. Don't use `bool`.
:::

## Periodic chains

Wrap indices with `%`

```{code-cell} ipython3
L, t = 6, 1.0
spins = ("up", "dn")

H = -t * sum(
    cdag((i + 1) % L, s) * c(i, s) + cdag(i, s) * c((i + 1) % L, s)
    for i in range(L)
    for s in spins
)
```

## Square and other lattices

Label sites by their coordinates and list the bonds

```{code-cell} ipython3
from fockit.algebra import sigma_x, sigma_y, sigma_z

Lx, Ly = 4, 4
sites = [(x, y) for x in range(Lx) for y in range(Ly)]
bonds = [
    ((x, y), ((x + dx) % Lx, (y + dy) % Ly))
    for x, y in sites
    for dx, dy in ((1, 0), (0, 1))
]

H = 0.25 * sum(
    f(*i) * f(*j) for i, j in bonds for f in (sigma_x, sigma_y, sigma_z)
)
```

For other lattices, only `bonds` changes.

## Hermitian conjugates

If you want to write only half the terms, add `hc`

```{code-cell} ipython3
from fockit.algebra import hc

hopping = sum(cdag((i + 1) % L, s) * c(i, s) for i in range(L) for s in spins)
H = -t * (hopping + hc(hopping))
```

To check an operator is Hermitian

```{code-cell} ipython3
from fockit.algebra import normal_order, zero

normal_order(H - hc(H)) == zero()
```

## Shifted interactions

Write the interaction as you would on paper, e.g. particle-hole symmetric
$U (\hat{n}_{i\uparrow} - \tfrac12)(\hat{n}_{i\downarrow} - \tfrac12)$

```{code-cell} ipython3
from fockit.algebra import nc

U = 4.0
H += U * sum((nc(i, "up") - 0.5) * (nc(i, "dn") - 0.5) for i in range(L))
```
