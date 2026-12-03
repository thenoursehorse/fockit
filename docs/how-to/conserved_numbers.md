---
file_format: mystnb
kernelspec:
  name: python3
---

# Fix particle number, magnetization and other diagonal quantities

Pass any operator that is diagonal in the occupation basis, with the eigenvalue
to keep, to `diagonal_symmetries`

```{code-cell} ipython3
from fockit.algebra import c, cdag, nc
from fockit.hilbert import FermionSpace, build_basis

L = 6
spins = ("up", "dn")
modes = [(i, s) for i in range(L) for s in spins]

N = sum(nc(*m) for m in modes)
Sz = 0.5 * sum(nc(i, "up") - nc(i, "dn") for i in range(L))

basis = build_basis({FermionSpace(): modes}, diagonal_symmetries={N: L, Sz: 0})
basis.dim
```

## Check a quantity is conserved

Normal order the commutator. Float coefficients that cancel leave round-off
behind, so drop it first

```{code-cell} ipython3
from fockit.algebra import commutator, drop_zeros, normal_order, zero

t, U = 1.0, 4.0
H = -t * sum(
    cdag((i + 1) % L, s) * c(i, s) + cdag(i, s) * c((i + 1) % L, s)
    for i in range(L)
    for s in spins
)
H += U * sum(nc(i, "up") * nc(i, "dn") for i in range(L))

drop_zeros(normal_order(commutator(H, Sz)), tol=1e-12) == zero()
```

## Constrained Hilbert spaces

Any diagonal operator works, not only sums over single modes. For a
$t$-$J$-like constraint, keep only states without double occupancy

```{code-cell} ipython3
double_occupancy = sum(nc(i, "up") * nc(i, "dn") for i in range(L))

projected = build_basis(
    {FermionSpace(): modes},
    diagonal_symmetries={N: L - 2, Sz: 0, double_occupancy: 0},
)
projected.dim
```

Single-mode sums ($N$, $S^z$) build only their sector. Other operators filter
it afterwards, so always give a single-mode one too.

## A target total spin

$\hat{\mathbf{S}}^2$ is not diagonal. The lowest state with total spin $S$ is
the lowest state with $S^z = S$ that is not in $S^z = S + 1$. For a spin
gap, compare $S^z = 0$ and $S^z = 1$

```{code-cell} ipython3
from fockit.hilbert import to_matrix
from fockit.solve import groundstate


def lowest(sz: float) -> float:
    sector = build_basis({FermionSpace(): modes}, diagonal_symmetries={N: L, Sz: sz})
    return groundstate(to_matrix(H, sector))[0]


lowest(1) - lowest(0)
```

To pick a total spin directly, add a penalty $\lambda \hat{\mathbf{S}}^2$ to
$\hat{H}$ and shift the energies back.
