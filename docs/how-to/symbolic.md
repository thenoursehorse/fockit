---
file_format: mystnb
kernelspec:
  name: python3
---

# Work with symbolic coefficients and other formats

Install the `sympy` extra: `pip install "fockit[sympy]"`.

## Symbolic coefficients

Any sympy expression can be a coefficient

```{code-cell} ipython3
import sympy

from fockit.algebra import c, cdag, hc, nc, normal_order

t, U = sympy.symbols("t U", real=True)
spins = ("up", "dn")
H = -t * sum(cdag(0, s) * c(1, s) + cdag(1, s) * c(0, s) for s in spins)
H += U * sum(nc(i, "up") * nc(i, "dn") for i in (0, 1))
H
```

Use `simplify_coeffs` to simplify them, e.g. to check a rotated mode is
canonical

```{code-cell} ipython3
from fockit.algebra import anticommutator, simplify_coeffs

theta = sympy.Symbol("theta", real=True)
d = sympy.cos(theta) * c(0) + sympy.sin(theta) * c(1)

simplify_coeffs(normal_order(anticommutator(d, hc(d))))
```

## Numbers for a matrix

`to_matrix` needs numbers. Substitute values term by term

```{code-cell} ipython3
from fockit.algebra import OpSum

values = {t: 1.0, U: 4.0}
H_numeric = OpSum({term: complex(coeff.subs(values)) for term, coeff in H.terms.items()})
H_numeric
```

Or write the Hamiltonian as a Python function of its parameters and skip sympy.

## LaTeX

```{code-cell} ipython3
from IPython.display import Math

from fockit.algebra import to_latex

Math(to_latex(normal_order(H)))
```

`to_text` gives the plain-text form shown by `print`.

## TRIQS

Fermionic operators convert to TRIQS operators, e.g. for its impurity solvers

```python
from fockit.algebra import to_triqs

H_triqs = to_triqs(H_numeric)
```
