---
file_format: mystnb
kernelspec:
  name: python3
---

# Your own algebra: Majorana zero modes

Majorana operators obey

$$
\hat{\gamma}_i \hat{\gamma}_j + \hat{\gamma}_j \hat{\gamma}_i = 2 \delta_{ij},
\qquad \hat{\gamma}_i^{\dagger} = \hat{\gamma}_i.
$$

fockit does not ship them. You will write their algebra, build the Kitaev chain
with it, and find its zero modes.

:::{tip}
`examples/majorana.py` has the same algebra.
:::

## The algebra

fockit needs three rules: what $\hat{\gamma}_i \hat{\gamma}_j$ becomes when
swapped, which order is normal, and the adjoint of one operator

```{code-cell} ipython3
from dataclasses import dataclass

from fockit.algebra import Monomial, Op, OpSum, SwapResult, mode_sort_key


@dataclass(frozen=True)
class MajoranaRules:
    def swap(self, left: Op, right: Op) -> SwapResult:
        if left == right:
            return SwapResult(terms=((1, ()),))  # γ γ = 1
        return SwapResult(terms=((-1, (right, left)),))  # γ_i γ_j = -γ_j γ_i

    def is_normal_ordered_pair(self, left: Op, right: Op) -> bool:
        return mode_sort_key(left.mode) < mode_sort_key(right.mode)

    def dagger(self, op: Op) -> Op:
        return op
```

Now make a constructor, like `c` and `cdag` for fermions

```{code-cell} ipython3
def gamma(j: int) -> OpSum:
    return OpSum({Monomial((Op(j, "γ", MajoranaRules()),)): 1})
```

Check the algebra

```{code-cell} ipython3
from fockit.algebra import normal_order

(
    normal_order(gamma(1) * gamma(0)),
    normal_order(gamma(0) * gamma(1) + gamma(1) * gamma(0)),
    normal_order(gamma(2) * gamma(2)),
)
```

## The Kitaev chain

Split each fermion $j$ into $\hat{\gamma}_{2j}$ and $\hat{\gamma}_{2j+1}$. With
$t = \Delta$ the chain is

$$
\hat{H} = \frac{i}{2} \left(
\mu \sum_{j=0}^{L-1} \hat{\gamma}_{2j} \hat{\gamma}_{2j+1}
+ w \sum_{j=0}^{L-2} \hat{\gamma}_{2j+1} \hat{\gamma}_{2j+2}
\right).
$$

At $\mu = 0$ the end Majoranas $\hat{\gamma}_0$ and $\hat{\gamma}_{2L-1}$ drop
out of $\hat{H}$

```{code-cell} ipython3
from fockit.algebra import hc

L = 8


def kitaev(mu: float, w: float = 1.0) -> OpSum:
    on_site = sum(gamma(2 * j) * gamma(2 * j + 1) for j in range(L))
    bonds = sum(gamma(2 * j + 1) * gamma(2 * j + 2) for j in range(L - 1))
    return 0.5j * (mu * on_site + w * bonds)


H = kitaev(mu=0.0)
normal_order(H - hc(H))
```

$\hat{H}$ is Hermitian.

## Back to fermions

A single Majorana has no Hilbert space of its own, so write each pair as a
fermion, $\hat{\gamma}_{2j} = \hat{c}^{}_j + \hat{c}^{\dagger}_j$ and
$\hat{\gamma}_{2j+1} = i (\hat{c}^{\dagger}_j - \hat{c}^{}_j)$

```{code-cell} ipython3
from fockit.algebra import c, cdag, substitute

to_fermions = {}
for j in range(L):
    to_fermions[gamma(2 * j)] = c(j) + cdag(j)
    to_fermions[gamma(2 * j + 1)] = 1j * (cdag(j) - c(j))

normal_order(substitute(gamma(0) * gamma(1), to_fermions))
```

Now solve it on the $2^L$ fermion states

```{code-cell} ipython3
from fockit.hilbert import FermionSpace, build_basis, to_matrix
from fockit.solve import eigh_full

basis = build_basis({FermionSpace(): range(L)})
energies, _ = eigh_full(to_matrix(substitute(H, to_fermions), basis))
energies[:4]
```

Notice every level is twofold degenerate: the two end Majoranas make one
fermion mode at zero energy.

## Splitting the zero modes

For $\mu \neq 0$ the end modes overlap through the chain and split. Sweep $\mu$

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np

mus = np.linspace(0.05, 1.5, 30)
splitting = []
for mu in mus:
    energies, _ = eigh_full(to_matrix(substitute(kitaev(mu), to_fermions), basis))
    splitting.append(energies[1] - energies[0])

plt.semilogy(mus, splitting, "o", label=f"$L = {L}$")
plt.semilogy(mus, mus**L, label=r"$(\mu / w)^L$")
plt.axvline(1, color="gray", lw=0.5)
plt.xlabel(r"$\mu / w$")
plt.ylabel("$E_1 - E_0$")
plt.legend();
```

Notice the splitting falls off as $(\mu / w)^L$ in the topological phase,
$\mu < w$, and is of order $w$ beyond it.
