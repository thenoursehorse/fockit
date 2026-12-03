# About mode order and fermion signs

## Basis states fix an order

A basis state is a list of levels, one per mode. For fermions it stands for

$$
|n_1 n_2 \dots\rangle =
(\hat{c}^{\dagger}_1)^{n_1} (\hat{c}^{\dagger}_2)^{n_2} \cdots |0\rangle,
$$

in a fixed mode order: the spaces in the order you give them, and the labels
within each space sorted. `basis.modes` shows it.

## String factors

Acting with $\hat{c}_j$ moves it past every earlier creation operator, so

$$
\hat{c}_j |\dots n_j \dots\rangle =
(-1)^{\sum_{k<j} n_k} \, n_j \, |\dots 0_j \dots\rangle.
$$

Each space gives the factor its operators pick up from each earlier mode of
the same space: $(-1)^{n_k}$ for fermions, $1$ for bosons and spins, a phase
for your own particles. Modes of other spaces give no factor, because
operators of different algebras commute.

The order changes the phase convention of the basis states, so matrix elements
can change sign. Spectra and expectation values do not.

## Symmetries reorder modes

A translation or reflection maps modes to other positions in the order.
Writing the image of a state back in the fixed order exchanges fermions, and
each exchange of two occupied fermions gives $-1$. fockit tracks these signs,
so the eigenvalue you ask for is that of the true symmetry operator. For
$N$ fermions on a ring, this is where the familiar boundary sign
$(-1)^{N-1}$ comes from.

On-site symmetries are also products in the mode order. A factor such as
$\hat{c}_i \pm \hat{c}^{\dagger}_i$ is odd, so reordering the factors, as a
reflection does, can change the sign of the whole product. That is why
particle-hole symmetry can anticommute with a reflection.

:::{seealso}
[About symmetry sectors](sectors.md).
:::
