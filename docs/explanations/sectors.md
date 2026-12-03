# About symmetry sectors

## Three kinds of symmetry

- **Diagonal**: operators diagonal in the occupation basis, such as $\hat{N}$
  and $\hat{S}^z$. Sums over single modes are used to generate only the states
  with the eigenvalue you ask for. Anything else filters those states.
- **Permutation**: relabellings of modes, such as translations, reflections,
  rotations and spin flips.
- **On-site**: products of single-mode operators that send each level to one
  level with a phase, such as $\prod_i \hat{\sigma}^x_i$ or particle-hole.

Symmetries are given as relabellings and as products of operators you already
have, not as matrices. That way they work for any algebra, including yours.

## Orbits

The permutation and on-site symmetries you give generate a group $G$. Each
element $g$ has an eigenvalue $\chi_g$, the product of the eigenvalues of the
symmetries that make it. A basis state stands for

$$
|r\rangle_\chi \propto \sum_{g \in G} \chi_g^* \, g |r\rangle,
$$

where $|r\rangle$ is the member of the orbit with the smallest index. The
dimension falls by roughly $|G|$.

If some $g$ leaves $|r\rangle$ unchanged up to a phase other than $\chi_g$,
the sum cancels and the orbit has no state in that sector. For example, the
Néel state is invariant under translation by two sites, so it appears only at
momenta where $e^{2iK} = 1$.

## Eigenvalues must fit

A symmetry of order $n$ has eigenvalues that are $n$-th roots of unity. If the
symmetries do not commute, as translation and reflection do not, the
eigenvalues of the products are constrained too. Each sector here is
one-dimensional, so it exists only where the symmetries can be diagonalized
together: reflection with translation only at $K = 0$ and $K = \pi$.
Eigenvalues that do not fit raise an error.

States in multiplets of non-commuting symmetries, such as the pair $\pm K$
under reflection, are in no one-dimensional sector. Away from $K = 0, \pi$,
use translation alone.

## On-site symmetries must be compatible

On-site symmetries must map the kept states onto themselves, and commute with
each other and with the permutations on those states. Particle-hole symmetry
shows why this needs checking. A reflection through a site reorders the odd
factors $\hat{c}_i \pm \hat{c}^{\dagger}_i$ and anticommutes with it. A
reflection through a bond commutes with it only at fixed particle number.
fockit checks and tells you which.

## Operators must respect the sector

`to_matrix` needs an operator that each symmetry maps to itself. An operator
that picks up a phase, such as $\hat{c}_k$ under translation, maps one sector
to another, so it needs a `source` basis. One that does neither, such as
$\hat{c}_0$, has to be split into parts that do, which `symmetry_components`
does.
