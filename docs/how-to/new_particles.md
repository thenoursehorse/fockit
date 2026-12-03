---
file_format: mystnb
kernelspec:
  name: python3
---

# Solve a model with your own particles

An algebra alone lets you manipulate operators. To build matrices you also need
the Hilbert space of one mode. If your particles can be written in terms of
fermions, bosons or spins, `substitute` them instead, as in
[Majorana zero modes](../tutorials/majorana.md).

Here, abelian anyons: bosons on a site that pick up $e^{i\theta}$ when they
pass each other,
$\hat{a}_j \hat{a}_k = e^{i\theta} \hat{a}_k \hat{a}_j$ for $j < k$.

## The algebra

```{code-cell} ipython3
import cmath
from dataclasses import dataclass
from enum import StrEnum

from fockit.algebra import Monomial, Op, OpSum, SwapResult, mode_sort_key


class Anyon(StrEnum):
    CREATE = "a†"
    ANNIHILATE = "a"


@dataclass(frozen=True)
class AnyonRules:
    theta: float

    def swap(self, left: Op, right: Op) -> SwapResult:
        if left.mode == right.mode:
            return SwapResult(terms=((1, ()), (1, (right, left))))  # a a† = 1 + a† a
        phase = cmath.exp(1j * self.theta)
        if left.kind is not right.kind:
            phase = phase.conjugate()
        if mode_sort_key(left.mode) > mode_sort_key(right.mode):
            phase = phase.conjugate()
        return SwapResult(terms=((phase, (right, left)),))

    def is_normal_ordered_pair(self, left: Op, right: Op) -> bool:
        if left.kind is not right.kind:
            return left.kind is Anyon.CREATE
        return mode_sort_key(left.mode) <= mode_sort_key(right.mode)

    def dagger(self, op: Op) -> Op:
        flip = Anyon.CREATE if op.kind is Anyon.ANNIHILATE else Anyon.ANNIHILATE
        return Op(op.mode, flip, self)


def a(j: int, theta: float) -> OpSum:
    return OpSum({Monomial((Op(j, Anyon.ANNIHILATE, AnyonRules(theta)),)): 1})


def adag(j: int, theta: float) -> OpSum:
    return OpSum({Monomial((Op(j, Anyon.CREATE, AnyonRules(theta)),)): 1})
```

## The local space

Subclass `LocalSpace` and give, for each operator kind, the level it sends each
level to with its amplitude (`action`), and the phase it picks up from each
earlier mode of the same space (`string_factor`), like the Jordan–Wigner string
of fermions

```{code-cell} ipython3
import numpy as np

from fockit.hilbert import LocalSpace


@dataclass(frozen=True)
class AnyonSpace(LocalSpace):
    theta: float
    n_max: int

    @property
    def rules(self) -> AnyonRules:
        return AnyonRules(self.theta)

    @property
    def dim(self) -> int:
        return self.n_max + 1

    def action(self, op: Op):
        level = np.arange(self.dim)
        if op.kind is Anyon.CREATE:
            amplitude = np.sqrt(level + 1).astype(complex)
            amplitude[-1] = 0
            return np.minimum(level + 1, self.n_max), amplitude
        return np.maximum(level - 1, 0), np.sqrt(level).astype(complex)

    def string_factor(self, op: Op):
        sign = 1 if op.kind is Anyon.ANNIHILATE else -1
        return np.exp(sign * 1j * self.theta * np.arange(self.dim))

    def exchange_factor(self):
        # only needed for permutation symmetries
        return np.ones((self.dim, self.dim), dtype=complex)
```

Each operator kind must send a level to at most one level. Build other local
operators as sums of kinds.

## Use it

As any built-in space. Two anyons on an open chain: $\theta = 0$ gives bosons,
and $\theta = \pi$ with `n_max=1` gives free fermions

```{code-cell} ipython3
from fockit.hilbert import build_basis, to_matrix
from fockit.solve import groundstate

L = 6
for theta, n_max in ((0.0, 2), (np.pi / 2, 2), (np.pi, 1)):
    H = -sum(
        adag(j + 1, theta) * a(j, theta) + adag(j, theta) * a(j + 1, theta)
        for j in range(L - 1)
    )
    basis = build_basis(
        {AnyonSpace(theta, n_max): range(L)},
        diagonal_symmetries={sum(adag(j, theta) * a(j, theta) for j in range(L)): 2},
    )
    print(theta, groundstate(to_matrix(H, basis))[0])
```

The free-fermion value is $-2[\cos(\pi/7) + \cos(2\pi/7)]$.

:::{seealso}
`examples/anyons.py`, and [About operator ordering](../explanations/ordering.md).
:::
