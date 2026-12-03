---
file_format: mystnb
kernelspec:
  name: python3
---

# Solve a Lindblad master equation

A dephasing fermion ring is used throughout.

```{code-cell} ipython3
import numpy as np

from fockit.algebra import c, cdag, left, liouvillian, nc, right
from fockit.hilbert import FermionSpace, build_basis, doubled, to_matrix, trace_vector
from fockit.solve import slowest_modes, steady_state

L, dephasing = 4, 0.4
sites = range(L)
H = -sum(cdag((i + 1) % L) * c(i) + cdag(i) * c((i + 1) % L) for i in sites)
N = sum(nc(i) for i in sites)

generator = liouvillian(H, [np.sqrt(dephasing) * nc(i) for i in sites])
spaces = doubled({FermionSpace(): sites})
```

## Weak and strong symmetries

If the jumps change $\hat{N}$ on both sides of $\rho$, as $\hat{c}\rho
\hat{c}^{\dagger}$ does, only $N_{\mathrm{left}} - N_{\mathrm{right}}$ is
conserved: a weak symmetry. If they commute with $\hat{N}$, as dephasing does,
$N_{\mathrm{left}}$ and $N_{\mathrm{right}}$ are each conserved: a strong
symmetry, with one steady state per $N$

```{code-cell} ipython3
for n in range(L + 1):
    sector = build_basis(spaces, diagonal_symmetries={left(N): n, right(N): n})
    rates, _ = slowest_modes(to_matrix(generator, sector), k=2)
    print(n, sector.dim, np.round(rates, 6))
```

:::{warning}
`to_matrix` drops transitions that leave the basis. Choose sectors the jumps
preserve.
:::

## Observables

$\mathrm{Tr}[\hat{A}\rho]$ is `trace @ (left(A) @ rho)`

```{code-cell} ipython3
sector = build_basis(spaces, diagonal_symmetries={left(N): 2, right(N): 2})
generator_matrix = to_matrix(generator, sector)
trace = trace_vector(sector)
rho = steady_state(generator_matrix, trace)

[float((trace @ (to_matrix(left(nc(i)), sector) @ rho)).real) for i in sites]
```

## The density matrix

To get $\rho$ as a matrix, give a basis of the original modes for its rows and
columns

```{code-cell} ipython3
from fockit.hilbert import density_matrix

system = build_basis({FermionSpace(): sites}, diagonal_symmetries={N: 2})
rho_matrix = density_matrix(rho, sector, system)
np.round(np.linalg.eigvalsh(rho_matrix), 6)
```

Dephasing drives each $N$ sector to the identity. With permutation symmetries,
call `expand_state` first.

## Bosons

Don't `normal_order` a generator acting on truncated bosons: the trace of
$\rho$ then leaks at the cutoff `n_max`.

:::{seealso}
[About Liouville space](../explanations/liouville.md).
:::
