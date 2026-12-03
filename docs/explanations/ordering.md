# About operators and normal ordering

## Operators are kept as written

An operator is a sum of products of single-mode operators, each product with a
coefficient. Multiplying two operators concatenates their products; nothing is
reordered or simplified. $\hat{n}_\uparrow \hat{n}_\downarrow$ stays
$\hat{c}^{\dagger}_\uparrow \hat{c}^{}_\uparrow \hat{c}^{\dagger}_\downarrow
\hat{c}^{}_\downarrow$ until you call `normal_order`. This keeps arithmetic
cheap and the output recognisable.

## An algebra is three rules

fockit knows nothing about fermions in particular. Every algebra, built in or
yours, is defined by

- `swap`: what a neighbouring pair becomes when exchanged, as a sum of
  products, e.g. $\hat{c}\hat{c}^{\dagger} = 1 - \hat{c}^{\dagger}\hat{c}$;
- `is_normal_ordered_pair`: whether a pair is already in order;
- `dagger`: the adjoint of one operator.

The rules must agree with each other: swapping a pair that is out of order has
to move the product towards normal order. Normal order is then unique, so to
compare two expressions, compare their normal orders.

## How normal ordering works

Each operator is inserted, from the right, into a product that is already
ordered. While it passes operators that it only exchanges with up to a
phase, it picks up the phase and moves on. At the first swap that does more,
such as $\hat{c}\hat{c}^{\dagger}$, the product branches into terms that are
ordered recursively. Insertions are cached.

Long products of anticommuting or commuting operators therefore cost $n^2$,
not $n^3$, and the cost is the same for every algebra. Pauli strings could be
multiplied faster as bitmasks, but then one algebra would follow a different
path from the rest, and yours would be slower than the built-in ones.

## Different algebras commute

Operators of different algebras always commute. In a normal-ordered product
they are grouped by algebra. So fermions in `FermionSpace` and fermion-like
particles of your own algebra commute; if they should anticommute, they must
be one algebra.
