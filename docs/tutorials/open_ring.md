---
file_format: mystnb
kernelspec:
  name: python3
---

# An open system: the pumped ring

Interacting spinless fermions on a ring, losing particles at rate $\gamma_l$
and gaining them at rate $\gamma_p$ on every site:

$$
\dot{\rho} = \mathcal{L}\rho = -i[\hat{H}, \rho]
+ \sum_k \left( \hat{L}_k \rho \hat{L}_k^{\dagger}
- \tfrac{1}{2} \{ \hat{L}_k^{\dagger} \hat{L}_k, \rho \} \right),
$$

$$
\hat{H} = -t \sum_i \left( \hat{c}^{\dagger}_{i+1} \hat{c}^{}_i + \mathrm{h.c.}
\right) + V \sum_i \hat{n}_i \hat{n}_{i+1},
\qquad \hat{L} \in \{ \sqrt{\gamma_l}\, \hat{c}_i,\ \sqrt{\gamma_p}\,
\hat{c}^{\dagger}_i \}.
$$

$\hat{H}$ conserves $\hat{N}$, so each site fills as
$\langle \hat{n}_i \rangle(t) = \frac{\gamma_p}{\gamma_l + \gamma_p}
\left(1 - e^{-(\gamma_l + \gamma_p) t}\right)$ from empty, whatever $t$ and $V$.
You will find the steady state and this relaxation.

:::{tip}
`examples/lindblad.py` also covers a strong symmetry.
:::

## The generator

First, write $\hat{H}$ and the jumps

```{code-cell} ipython3
import numpy as np

from fockit.algebra import c, cdag, liouvillian, nc

L, t, V = 4, 1.0, 0.7
loss, pump = 0.6, 0.3
sites = range(L)

H = -t * sum(cdag((i + 1) % L) * c(i) + cdag(i) * c((i + 1) % L) for i in sites)
H += V * sum(nc(i) * nc((i + 1) % L) for i in sites)
jumps = [np.sqrt(loss) * c(i) for i in sites]
jumps += [np.sqrt(pump) * cdag(i) for i in sites]

generator = liouvillian(H, jumps)
```

`generator` is an ordinary operator expression. `left(A)` stands for
$\rho \to \hat{A}\rho$ and `right(B)` for $\rho \to \rho\hat{B}$

```{code-cell} ipython3
from fockit.algebra import left, right

liouvillian(H, []) == -1j * (left(H) - right(H))
```

## Liouville space

$\rho$ becomes a vector of its elements $\rho_{mn}$. `doubled` adds a copy of
each mode for the column index $n$

```{code-cell} ipython3
from fockit.hilbert import FermionSpace, build_basis, doubled

spaces = doubled({FermionSpace(): sites})
build_basis(spaces).dim
```

That is $4^L$. Now use symmetries as for states. A jump changes $\hat{N}$ on both
sides of $\rho$ at once, so only $N_{\mathrm{left}} - N_{\mathrm{right}}$ is
conserved. The steady state has it zero and is translation invariant

```{code-cell} ipython3
N = sum(nc(i) for i in sites)
shift = {i: (i + 1) % L for i in sites}

basis = build_basis(
    spaces,
    diagonal_symmetries={left(N) - right(N): 0},
    permutation_symmetries=[(shift, 1)],
)
basis.dim
```

## Steady state

`trace` is the identity as a vector, so `trace @ rho` is
$\mathrm{Tr}\,\rho$. Find $\mathcal{L}\rho = 0$ with $\mathrm{Tr}\,\rho = 1$

```{code-cell} ipython3
from fockit.hilbert import to_matrix, trace_vector
from fockit.solve import steady_state

generator_matrix = to_matrix(generator, basis)
trace = trace_vector(basis)
rho = steady_state(generator_matrix, trace)

number = to_matrix(left(N), basis)
print((trace @ (number @ rho)).real / L, pump / (loss + pump))
```

## Relaxation

Start from the empty ring. `expm_multiply_evolve` applies $e^{-i\hat{H}t}$, so
pass $i\mathcal{L}$ to get $e^{\mathcal{L}t}$

```{code-cell} ipython3
import matplotlib.pyplot as plt

from fockit.hilbert import state_index
from fockit.solve import expm_multiply_evolve

empty = np.zeros(basis.dim, dtype=complex)
empty[state_index(basis, np.zeros(2 * L, dtype=int))] = 1

times = np.linspace(0, 6, 25)
history = expm_multiply_evolve(1j * generator_matrix, empty, times)
filling = (history @ number.T @ trace).real / L

plt.plot(times, filling, "o", label="fockit")
exact = pump / (loss + pump) * (1 - np.exp(-(loss + pump) * times))
plt.plot(times, exact, label="exact")
plt.xlabel("$t$")
plt.ylabel(r"$\langle \hat{n}_i \rangle$")
plt.legend();
```

## Decay rates

The eigenvalues of $\mathcal{L}$ with the largest real part: $0$ for the
steady state, then the slowest decays

```{code-cell} ipython3
from fockit.solve import slowest_modes

rates, _ = slowest_modes(generator_matrix, k=3)
np.round(rates, 6)
```

Notice the slowest decay rate in this sector is $\gamma_l + \gamma_p$, the rate
in the filling curve.
