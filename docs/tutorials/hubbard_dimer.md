---
file_format: mystnb
kernelspec:
  name: python3
---

# The Hubbard dimer

Two sites, two spins:

$$
\hat{H} = -t \sum_{\sigma}
\left( \hat{c}^{\dagger}_{0\sigma} \hat{c}^{}_{1\sigma} + \mathrm{h.c.} \right)
+ U \sum_{i} \hat{n}_{i\uparrow} \hat{n}_{i\downarrow}.
$$

At half filling the ground-state energy is

$$
E_0 = \frac{U - \sqrt{U^2 + 16 t^2}}{2}.
$$

You will build $\hat{H}$, solve it with {{ED}}, and check $E_0$.

:::{tip}
`examples/hubbard.py` does the same for a ring of six sites.
:::

## Operators

First, write $\hat{H}$ as it is written above. A mode is labelled by anything
hashable, here a tuple `(site, spin)`

```{code-cell} ipython3
from fockit.algebra import c, cdag, nc, normal_order

t, U = 1.0, 4.0
spins = ("up", "dn")

hopping = -t * sum(cdag(0, s) * c(1, s) + cdag(1, s) * c(0, s) for s in spins)
double_occupancy = sum(nc(i, "up") * nc(i, "dn") for i in (0, 1))
H = hopping + U * double_occupancy
H
```

Products are kept as written. Now normal order the double occupancy

```{code-cell} ipython3
normal_order(double_occupancy)
```

Notice the sign: moving $\hat{c}^{\dagger}_{i\downarrow}$ past
$\hat{c}_{i\uparrow}$ anticommutes them.

## Basis

Now give the modes a Hilbert space. Each fermion mode has two levels, so the
Fock space has $2^4$ states

```{code-cell} ipython3
from fockit.hilbert import FermionSpace, build_basis

modes = [(i, s) for i in (0, 1) for s in spins]
full = build_basis({FermionSpace(): modes})
full.dim
```

## Spectrum

Turn $\hat{H}$ into a sparse matrix on this basis and diagonalize it

```{code-cell} ipython3
import numpy as np

from fockit.hilbert import to_matrix
from fockit.solve import eigh_full

energies, _ = eigh_full(to_matrix(H, full))
np.round(energies, 4)
```

Notice the lowest energy is $-t$, not $E_0$. The Fock space holds every
filling, and one electron in the bonding orbital beats two.

## Half filling

Keep only $N = 2$ and $S^z = 0$

```{code-cell} ipython3
N = sum(nc(i, s) for i in (0, 1) for s in spins)
Sz = 0.5 * sum(nc(i, "up") - nc(i, "dn") for i in (0, 1))

half_filled = build_basis(
    {FermionSpace(): modes}, diagonal_symmetries={N: 2, Sz: 0}
)
half_filled.dim
```

Four states are left. Each row is a state, each column the occupation of a mode

```{code-cell} ipython3
[label for _, label in half_filled.modes], half_filled.levels
```

Now find the ground state in this sector and compare with $E_0$

```{code-cell} ipython3
from fockit.solve import groundstate

E0, psi = groundstate(to_matrix(H, half_filled))
print(E0, (U - np.sqrt(U**2 + 16 * t**2)) / 2)
```

## Double occupancy

Operators become matrices on the same basis. The expectation value
$\langle \hat{D} \rangle$ of the double occupancy is

```{code-cell} ipython3
from fockit.hilbert import expectation

expectation(to_matrix(double_occupancy, half_filled), psi).real
```

By Hellmann–Feynman it equals $\partial E_0 / \partial U$

```{code-cell} ipython3
print(0.5 - U / (2 * np.sqrt(U**2 + 16 * t**2)))
```

## The crossover in $U$

Finally, sweep $U$. Only the coefficient changes, so the basis and the hopping
matrix are reused

```{code-cell} ipython3
import matplotlib.pyplot as plt

K = to_matrix(hopping, half_filled)
V = to_matrix(double_occupancy, half_filled)

Us = np.linspace(0, 12, 25)
D = []
for u in Us:
    _, psi = groundstate(K + u * V)
    D.append(expectation(V, psi).real)

plt.plot(Us, D, "o", label="fockit")
plt.plot(Us, 0.5 - Us / (2 * np.sqrt(Us**2 + 16 * t**2)), label="exact")
plt.xlabel("$U/t$")
plt.ylabel(r"$\langle \hat{D} \rangle$")
plt.legend();
```

Notice $\langle \hat{D} \rangle$ falls from $1/2$ (uncorrelated) towards $0$:
charge fluctuations freeze out and a spin singlet with superexchange
$J = 4t^2/U$ remains.
