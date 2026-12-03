---
file_format: mystnb
kernelspec:
  name: python3
---

# Couple electrons, phonons and spins

Operators of different particles commute, so write the Hamiltonian as usual.
Here a Holstein dimer: one electron, a phonon on each site

$$
\hat{H} = -t \sum_{\langle ij \rangle} \hat{c}^{\dagger}_i \hat{c}^{}_j
+ \omega \sum_i \hat{b}^{\dagger}_i \hat{b}^{}_i
+ g \sum_i \hat{n}_i (\hat{b}^{}_i + \hat{b}^{\dagger}_i).
$$

```{code-cell} ipython3
from fockit.algebra import b, bdag, c, cdag, nc

t, omega, g = 1.0, 1.0, 1.0
H = -t * (cdag(0) * c(1) + cdag(1) * c(0))
H += sum(omega * bdag(i) * b(i) + g * nc(i) * (b(i) + bdag(i)) for i in (0, 1))
```

## Build the basis

Give each particle its space. Bosons need a cutoff `n_max`

```{code-cell} ipython3
from fockit.hilbert import BosonSpace, FermionSpace, build_basis

N = nc(0) + nc(1)


def holstein_basis(n_max: int):
    return build_basis(
        {FermionSpace(): [0, 1], BosonSpace(n_max=n_max): [0, 1]},
        diagonal_symmetries={N: 1},
    )
```

Labels may repeat across spaces: `c(0)` and `b(0)` are different modes.

## Converge the boson cutoff

Increase `n_max` until the quantity you want stops changing

```{code-cell} ipython3
from fockit.hilbert import to_matrix
from fockit.solve import groundstate

for n_max in (2, 4, 8, 12):
    basis = holstein_basis(n_max)
    E0, _ = groundstate(to_matrix(H, basis))
    print(n_max, basis.dim, E0)
```

## Spins

Pauli operators work the same way, with `PauliSpace()`. For a Jaynes–Cummings
cavity, conserve the excitation number $\hat{b}^{\dagger}\hat{b} +
\hat{\sigma}^{+}\hat{\sigma}^{-}$

```{code-cell} ipython3
from fockit.algebra import sigma_z, sm, sp
from fockit.hilbert import PauliSpace
from fockit.solve import eigh_full

H = bdag(0) * b(0) + 0.5 * sigma_z(0) + 0.1 * (sp(0) * b(0) + sm(0) * bdag(0))
excitations = bdag(0) * b(0) + sp(0) * sm(0)

basis = build_basis(
    {BosonSpace(n_max=5): [0], PauliSpace(): [0]},
    diagonal_symmetries={excitations: 1},
)
eigh_full(to_matrix(H, basis))[0]
```

The vacuum Rabi splitting is $2g = 0.2$.

:::{seealso}
`examples/mixed.py` for a Jaynes–Cummings–Hubbard ring.
:::
