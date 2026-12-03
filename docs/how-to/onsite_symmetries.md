---
file_format: mystnb
kernelspec:
  name: python3
---

# Use spin-flip, spin-inversion and particle-hole symmetries

An on-site symmetry is a product of single-mode operators,
$\hat{U} = \prod_m \hat{u}_m$. Give the factors and the eigenvalue to keep in
`onsite_symmetries`.

## Spin inversion

For spins, $\prod_i \hat{\sigma}^x_i$ at $S^z = 0$

```{code-cell} ipython3
from fockit.algebra import sigma_x, sigma_y, sigma_z
from fockit.hilbert import PauliSpace, build_basis, to_matrix
from fockit.solve import groundstate

L = 10
H = 0.25 * sum(
    f(i) * f((i + 1) % L) for i in range(L) for f in (sigma_x, sigma_y, sigma_z)
)
Sz = 0.5 * sum(sigma_z(i) for i in range(L))

for parity in (1, -1):
    sector = build_basis(
        {PauliSpace(): range(L)},
        diagonal_symmetries={Sz: 0},
        onsite_symmetries=[([sigma_x(i) for i in range(L)], parity)],
    )
    print(parity, sector.dim, groundstate(to_matrix(H, sector))[0])
```

## Spin flip for electrons

Exchanging $\uparrow$ and $\downarrow$ is a relabelling, so it goes in
`permutation_symmetries`

```{code-cell} ipython3
from fockit.algebra import c, cdag, nc
from fockit.hilbert import FermionSpace

L, U = 4, 4.0
spins = ("up", "dn")
modes = [(i, s) for i in range(L) for s in spins]
H = -sum(
    cdag((i + 1) % L, s) * c(i, s) + cdag(i, s) * c((i + 1) % L, s)
    for i in range(L)
    for s in spins
)
H += U * sum((nc(i, "up") - 0.5) * (nc(i, "dn") - 0.5) for i in range(L))
N = sum(nc(*m) for m in modes)
Sz = 0.5 * sum(nc(i, "up") - nc(i, "dn") for i in range(L))

flip = {(i, "up"): (i, "dn") for i in range(L)} | {(i, "dn"): (i, "up") for i in range(L)}
for parity in (1, -1):
    sector = build_basis(
        {FermionSpace(): modes},
        diagonal_symmetries={N: L, Sz: 0},
        permutation_symmetries=[(flip, parity)],
    )
    print(parity, sector.dim, groundstate(to_matrix(H, sector))[0])
```

## Particle-hole

On a bipartite lattice at half filling,
$\hat{c}_{i\sigma} \to (-1)^i \hat{c}^{\dagger}_{i\sigma}$. Each factor is
$\hat{c}_{i\sigma} + (-1)^i \hat{c}^{\dagger}_{i\sigma}$

```{code-cell} ipython3
particle_hole = [c(i, s) + (-1) ** i * cdag(i, s) for i, s in modes]

for parity in (1, -1):
    sector = build_basis(
        {FermionSpace(): modes},
        diagonal_symmetries={N: L, Sz: 0},
        onsite_symmetries=[(particle_hole, parity)],
    )
    print(parity, sector.dim, groundstate(to_matrix(H, sector))[0])
```

$\hat{H}$ must be particle-hole symmetric, as here with
$(\hat{n}_{i\uparrow} - \tfrac12)(\hat{n}_{i\downarrow} - \tfrac12)$.

## $\mathbb{Z}_n$ charges

For a phase $\omega^{q_m}$ on each occupied mode, write each factor as
$\hat{c}_m \hat{c}^{\dagger}_m + \omega^{q_m} \hat{c}^{\dagger}_m \hat{c}_m$.
E.g. $C_3$ orbital charges $q = 0, 1, 2$ and the sector with eigenvalue
$\omega^k$

```python
w = np.exp(2j * np.pi / 3)
c3 = [c(*m) * cdag(*m) + w ** charge[m] * cdag(*m) * c(*m) for m in modes]
onsite_symmetries = [(c3, w**k)]
```

## Combining

On-site symmetries must commute with each other and with the permutation
symmetries on the states kept. Combine them as separate list entries.

:::{seealso}
[About symmetry sectors](../explanations/sectors.md).
:::
