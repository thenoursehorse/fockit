---
file_format: mystnb
kernelspec:
  name: python3
---

# Get the Pauli strings of a Hamiltonian

For a quantum computer, a fermion model becomes a sum of Pauli strings. Map it
with Jordan–Wigner and normal order

```{code-cell} ipython3
from fockit.algebra import c, cdag, identity, nc, normal_order, sigma_z, sm, sp, substitute

L, V = 4, 1.0
H_fermion = -sum(cdag(j + 1) * c(j) + cdag(j) * c(j + 1) for j in range(L - 1))
H_fermion += V * sum((nc(j) - 0.5) * (nc(j + 1) - 0.5) for j in range(L - 1))

jordan_wigner = {}
for j in range(L):
    string = identity()
    for k in range(j):
        string = string * sigma_z(k)
    jordan_wigner[c(j)] = string * sm(j)
    jordan_wigner[cdag(j)] = string * sp(j)

H = normal_order(substitute(H_fermion, jordan_wigner))
H
```

## List the strings

`H.terms` maps each string to its coefficient

```{code-cell} ipython3
from fockit.algebra import OpSum

strings = [OpSum({string: 1}) for string in H.terms]
len(strings)
```

## Group commuting strings

Strings in a group can be measured together

```{code-cell} ipython3
from fockit.algebra import commutator, zero

groups = []
for string in strings:
    for group in groups:
        if all(normal_order(commutator(string, other)) == zero() for other in group):
            group.append(string)
            break
    else:
        groups.append([string])

[[str(s) for s in group] for group in groups]
```

## Exact reference

The Pauli Hamiltonian and the fermion one have the same spectrum

```{code-cell} ipython3
from fockit.hilbert import FermionSpace, PauliSpace, build_basis, to_matrix
from fockit.solve import groundstate

(
    groundstate(to_matrix(H, build_basis({PauliSpace(): range(L)})))[0],
    groundstate(to_matrix(H_fermion, build_basis({FermionSpace(): range(L)})))[0],
)
```
