---
file_format: mystnb
kernelspec:
  name: python3
---

# Evolve a state in time

A quench of the XXZ chain from the Néel state, measuring the staggered
magnetization, is used throughout.

```{code-cell} ipython3
import numpy as np

from fockit.algebra import sigma_x, sigma_y, sigma_z
from fockit.hilbert import PauliSpace, build_basis, state_index, to_matrix

L, Delta = 10, 0.5
bonds = [(i, (i + 1) % L) for i in range(L)]
H = 0.25 * sum(
    sigma_x(i) * sigma_x(j) + sigma_y(i) * sigma_y(j) + Delta * sigma_z(i) * sigma_z(j)
    for i, j in bonds
)
Sz = 0.5 * sum(sigma_z(i) for i in range(L))
basis = build_basis({PauliSpace(): range(L)}, diagonal_symmetries={Sz: 0})
H_matrix = to_matrix(H, basis)

neel = np.zeros(basis.dim, dtype=complex)
neel[state_index(basis, [i % 2 for i in range(L)])] = 1
staggered = to_matrix(0.5 * sum((-1) ** i * sigma_z(i) for i in range(L)), basis)
```

## A few times

`expm_multiply_evolve` is exact to machine precision. Uniform times starting at
$0$ are stepped, not recomputed

```{code-cell} ipython3
from fockit.hilbert import expectation
from fockit.solve import expm_multiply_evolve

times = np.linspace(0, 10, 101)
states = expm_multiply_evolve(H_matrix, neel, times)
m_s = [expectation(staggered, state).real / L for state in states]
np.round(m_s[::20], 4)
```

Rows of `states` are $e^{-i\hat{H}t}|\psi\rangle$ at each time.

## Many times

If you want many times with the same $\hat{H}$, a Chebyshev expansion is
built once and reused

```{code-cell} ipython3
from fockit.solve import chebyshev_evolve

np.abs(chebyshev_evolve(H_matrix, neel, times) - states).max()
```

## Trotter circuits

To mimic a quantum circuit, split $\hat{H}$ into fragments, e.g. even and odd
bonds, and apply a Suzuki–Trotter sequence of their exponentials

```{code-cell} ipython3
from fockit.solve import suzuki_trotter_sequence, trotter_evolve

fragments = [
    0.25 * sum(
        sigma_x(i) * sigma_x(j) + sigma_y(i) * sigma_y(j) + Delta * sigma_z(i) * sigma_z(j)
        for i, j in bonds[parity::2]
    )
    for parity in (0, 1)
]
dt = times[1]
for order in (1, 2, 4):
    schedule = suzuki_trotter_sequence(len(fragments), -1j * dt, order=order)
    trotter = trotter_evolve(
        [to_matrix(f, basis) for f in fragments], neel, schedule, len(times) - 1
    )
    print(order, np.abs(trotter - states).max())
```

A real `dt`, e.g. `-dtau`, gives imaginary-time evolution.

## Open systems

For $\dot{\rho} = \mathcal{L}\rho$, pass $i\mathcal{L}$, so the evolution is
$e^{\mathcal{L}t}$.

:::{seealso}
[The pumped ring](../tutorials/open_ring.md).
:::
