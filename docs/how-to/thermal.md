---
file_format: mystnb
kernelspec:
  name: python3
---

# Compute finite-temperature properties

The Heisenberg ring below is used throughout.

```{code-cell} ipython3
import numpy as np

from fockit.algebra import sigma_x, sigma_y, sigma_z
from fockit.hilbert import PauliSpace, build_basis, to_matrix

L = 8
sites = range(L)
H = 0.25 * sum(
    f(i) * f((i + 1) % L) for i in sites for f in (sigma_x, sigma_y, sigma_z)
)
basis = build_basis({PauliSpace(): sites})
H_matrix = to_matrix(H, basis)
```

## Small systems: full {{ED}}

Diagonalize once, then evaluate $\mathrm{Tr}[\hat{O} e^{-\beta \hat{H}}]/Z$ at
any $\beta$

```{code-cell} ipython3
from fockit.solve import eigh_full, thermal_expectation

energies, states = eigh_full(H_matrix)
nn = to_matrix(0.25 * sigma_z(0) * sigma_z(1), basis)

[thermal_expectation(nn, energies, states, beta).real for beta in (0.5, 1.0, 2.0)]
```

## Thermodynamics from sectors

The energy, entropy and specific heat need only the spectrum. Collect it sector
by sector, then sum Boltzmann weights. Here, the temperature of the
specific-heat peak

```{code-cell} ipython3
Sz = 0.5 * sum(sigma_z(i) for i in sites)
sectors = [
    build_basis({PauliSpace(): sites}, diagonal_symmetries={Sz: m})
    for m in np.arange(-L / 2, L / 2 + 1)
]
spectrum = np.concatenate([eigh_full(to_matrix(H, s))[0] for s in sectors])

T = np.linspace(0.05, 3, 60)
weights = np.exp(-(spectrum[None, :] - spectrum.min()) / T[:, None])
Z = weights.sum(axis=1)
E = (weights * spectrum).sum(axis=1) / Z
E2 = (weights * spectrum**2).sum(axis=1) / Z
specific_heat = (E2 - E**2) / T**2 / L
T[np.argmax(specific_heat)]
```

For a canonical ensemble, use one particle-number sector. For a grand-canonical
one, use all of them with $\hat{H} - \mu \hat{N}$.

## Large systems: {{TPQ}} states

When the full spectrum is out of reach, average over random states
$e^{-\beta \hat{H}/2} |r\rangle$. The error falls with the number of samples and
with the Hilbert-space dimension

```{code-cell} ipython3
from fockit.solve import tpq_thermal_expectation

beta = 1.0
tpq = tpq_thermal_expectation(nn, H_matrix, beta, n_samples=50, seed=0).real
ed = thermal_expectation(nn, energies, states, beta).real
tpq, ed
```

For your own averaging, e.g. error bars, sample states with `tpq_state`.
