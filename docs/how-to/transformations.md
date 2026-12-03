---
file_format: mystnb
kernelspec:
  name: python3
---

# Change basis: Jordan–Wigner, band and Bogoliubov transformations

`substitute` replaces single operators by expressions. Normal order the result
to simplify it.

## Bonding and antibonding orbitals

Write $\hat{c}_{0,1} = (\hat{d}_{+} \pm \hat{d}_{-})/\sqrt{2}$ in the dimer

```{code-cell} ipython3
import numpy as np

from fockit.algebra import c, cdag, hc, normal_order, substitute

t = 1.0
H = -t * (cdag(0) * c(1) + cdag(1) * c(0))

to_bands = {
    c(0): (c("+") + c("-")) * (1 / np.sqrt(2)),
    c(1): (c("+") - c("-")) * (1 / np.sqrt(2)),
}
to_bands |= {hc(old): hc(new) for old, new in to_bands.items()}

normal_order(substitute(H, to_bands))
```

Give both $\hat{c}$ and $\hat{c}^{\dagger}$: each is a separate key.

## Bogoliubov

The same, with creation operators mixed in. For
$\hat{c}_{\uparrow} = u \hat{\gamma}_{1} + v \hat{\gamma}^{\dagger}_{2}$,
$\hat{c}^{\dagger}_{\downarrow} = -v \hat{\gamma}_{1} + u
\hat{\gamma}^{\dagger}_{2}$, check the result is canonical

```{code-cell} ipython3
from fockit.algebra import anticommutator

u, v = np.cos(0.3), np.sin(0.3)
bogoliubov = {
    c("up"): u * c(1) + v * cdag(2),
    cdag("dn"): -v * c(1) + u * cdag(2),
}
bogoliubov |= {hc(old): hc(new) for old, new in bogoliubov.items()}

normal_order(
    anticommutator(substitute(c("up"), bogoliubov), substitute(cdag("up"), bogoliubov))
)
```

## Jordan–Wigner

$\hat{c}_j = \left(\prod_{k<j} \hat{\sigma}^z_k\right) \hat{\sigma}^{-}_j$

```{code-cell} ipython3
from fockit.algebra import identity, sigma_z, sm, sp

L = 4
jordan_wigner = {}
for j in range(L):
    string = identity()
    for k in range(j):
        string = string * sigma_z(k)
    jordan_wigner[c(j)] = string * sm(j)
    jordan_wigner[cdag(j)] = string * sp(j)

chain = -sum(cdag(j + 1) * c(j) + cdag(j) * c(j + 1) for j in range(L - 1))
normal_order(substitute(chain, jordan_wigner))
```

The open chain becomes the XY chain. With periodic boundaries the last bond
keeps a string over the whole chain.

## Relabel modes

`substitute_modes` maps labels, e.g. to move a cluster or rename spins

```{code-cell} ipython3
from fockit.algebra import nc, substitute_modes

bond = cdag(0, "up") * c(1, "up") + nc(0, "dn")
substitute_modes(bond, {(0, "up"): (5, "up"), (1, "up"): (6, "up"), (0, "dn"): (5, "dn")})
```
