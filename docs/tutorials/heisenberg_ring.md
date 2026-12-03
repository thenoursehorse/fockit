---
file_format: mystnb
kernelspec:
  name: python3
---

# Symmetry sectors of the Heisenberg ring

The spin-1/2 Heisenberg antiferromagnet on a ring of $L$ sites,

$$
\hat{H} = \sum_{i} \hat{\mathbf{S}}_i \cdot \hat{\mathbf{S}}_{i+1},
\qquad \hat{\mathbf{S}}_i = \tfrac{1}{2} \hat{\boldsymbol{\sigma}}_i,
$$

conserves $\hat{S}^z$, momentum, reflection parity and spin inversion. You will
split the spectrum into these sectors and see that nothing is lost.

:::{tip}
`examples/heisenberg.py` does the same for $L = 16$.
:::

## The model

First, write $\hat{H}$ and $\hat{S}^z$ with Pauli operators

```{code-cell} ipython3
import numpy as np

from fockit.algebra import sigma_x, sigma_y, sigma_z

L = 12
sites = range(L)

H = 0.25 * sum(
    f(i) * f((i + 1) % L) for i in sites for f in (sigma_x, sigma_y, sigma_z)
)
Sz = 0.5 * sum(sigma_z(i) for i in sites)
```

## Fixed $S^z$

Now build the $S^z = 0$ sector. It has $\binom{12}{6}$ of the $2^{12}$ states

```{code-cell} ipython3
from fockit.hilbert import PauliSpace, build_basis

space = {PauliSpace(): sites}
sz0 = build_basis(space, diagonal_symmetries={Sz: 0})
sz0.dim
```

Diagonalize it and compare the energy per site with the Bethe-ansatz result
$1/4 - \ln 2$ for $L \to \infty$

```{code-cell} ipython3
from fockit.hilbert import to_matrix
from fockit.solve import eigh_full

energies, _ = eigh_full(to_matrix(H, sz0))
print(energies[0] / L, 0.25 - np.log(2))
```

## Momentum

A translation $i \to i + 1$ is a relabelling of modes. Give it as a `dict`, with
the eigenvalue $e^{iK}$, $K = 2\pi k / L$, to keep

```{code-cell} ipython3
shift = {i: (i + 1) % L for i in sites}

momentum_sectors = [
    build_basis(
        space,
        diagonal_symmetries={Sz: 0},
        permutation_symmetries=[(shift, np.exp(2j * np.pi * k / L))],
    )
    for k in range(L)
]
[sector.dim for sector in momentum_sectors]
```

Notice the dimensions add up to `sz0.dim`. Now diagonalize each sector and
compare the combined spectrum with the one above

```{code-cell} ipython3
by_k = [eigh_full(to_matrix(H, sector))[0] for sector in momentum_sectors]
np.allclose(np.sort(np.concatenate(by_k)), energies)
```

## Spinons

The lowest $S^z = 1$ state at each $K$ traces the lower edge of the two-spinon
continuum, $\frac{\pi}{2} |\sin K|$ for $L \to \infty$

```{code-cell} ipython3
import matplotlib.pyplot as plt

from fockit.solve import groundstate

E0 = energies[0]
K = 2 * np.pi * np.arange(L) / L
gaps = [
    groundstate(
        to_matrix(
            H,
            build_basis(
                space,
                diagonal_symmetries={Sz: 1},
                permutation_symmetries=[(shift, np.exp(1j * k))],
            ),
        )
    )[0]
    - E0
    for k in K
]

Ks = np.linspace(0, 2 * np.pi, 200)
plt.plot(K, gaps, "o", label=f"$L = {L}$")
plt.plot(Ks, 0.5 * np.pi * np.abs(np.sin(Ks)), label=r"$\frac{\pi}{2}|\sin K|$")
plt.xlabel("$K$")
plt.ylabel("$E - E_0$")
plt.legend();
```

Notice the gap at $K = \pi$ does not close: it is a finite-size gap.

## All the symmetries

The ground state is at $K = 0$, even under reflection $i \to L - 1 - i$, and
even under flipping every spin. Spin inversion is a product of on-site
operators, $\prod_i \hat{\sigma}^x_i$, so it is given as a list of factors

```{code-cell} ipython3
reflection = {i: L - 1 - i for i in sites}

symmetric = build_basis(
    space,
    diagonal_symmetries={Sz: 0},
    permutation_symmetries=[(shift, 1), (reflection, 1)],
    onsite_symmetries=[([sigma_x(i) for i in sites], 1)],
)
E0_symmetric, psi = groundstate(to_matrix(H, symmetric))
print(symmetric.dim, E0_symmetric - E0)
```

The same ground state from 35 states instead of 924.

## Correlations

$\hat{S}^z_0 \hat{S}^z_r$ is not translation invariant, so it has no matrix in
`symmetric`. Expand $|\psi\rangle$ back into `sz0` and measure there

```{code-cell} ipython3
from fockit.hilbert import expand_state, expectation

psi_sz0 = expand_state(psi, symmetric, sz0)
correlations = [
    expectation(to_matrix(0.25 * sigma_z(0) * sigma_z(r), sz0), psi_sz0).real
    for r in sites
]

plt.plot(sites, correlations, "o-")
plt.axhline(0, color="gray", lw=0.5)
plt.xlabel("$r$")
plt.ylabel(r"$\langle \hat{S}^z_0 \hat{S}^z_r \rangle$");
```

Notice the antiferromagnetic sign alternation, and $1/4$ at $r = 0$.
