# About Liouville space

## Density matrices as vectors

A density matrix $\rho = \sum_{mn} \rho_{mn} |m\rangle\langle n|$ is written as
the vector of its elements, $|m\rangle \otimes |n\rangle$. The column index
$n$ needs its own modes. `doubled` adds, for every space, a conjugate copy with
the same labels. A basis state of the doubled space is a pair $(m, n)$ and
stands for $|m\rangle\langle n|$.

## Superoperators are operators

$\rho \to \hat{A}\rho$ acts on the row index, so it is $\hat{A}$ itself,
`left(A)`. $\rho \to \rho\hat{B}$ acts on the column index with the
transposed matrix, which `right(B)` builds from conjugated copies of the
operators. Products reverse: `right(A) * right(B)` is `right(B * A)`. Left and
right operators belong to different algebras, so they commute.

The Lindblad generator is then an ordinary operator expression,

$$
\mathcal{L} = -i\left(\hat{H}_{\mathrm{L}} - \hat{H}_{\mathrm{R}}\right)
+ \sum_k \left( \hat{L}_{k,\mathrm{L}} \hat{L}^{\dagger}_{k,\mathrm{R}}
- \tfrac12 (\hat{L}^{\dagger}_k \hat{L}_k)_{\mathrm{L}}
- \tfrac12 (\hat{L}^{\dagger}_k \hat{L}_k)_{\mathrm{R}} \right),
$$

and bases, symmetries and `to_matrix` work on it unchanged.

## Weak and strong symmetries

A unitary $\hat{U}$ is a weak symmetry if $\hat{U} \otimes \hat{U}^*$ commutes
with $\mathcal{L}$. For $\hat{N}$ that means conserving
$N_{\mathrm{L}} - N_{\mathrm{R}}$, as loss and pump do. It is a strong symmetry
if $\hat{U}$ commutes with $\hat{H}$ and with every jump, as dephasing does.
Then $N_{\mathrm{L}}$ and $N_{\mathrm{R}}$ are conserved separately, and each
sector $N_{\mathrm{L}} = N_{\mathrm{R}}$ has its own steady state.

Only sectors containing the identity have a trace. The others hold coherences
and decay.

## Truncated bosons

`liouvillian` does not normal order. For bosons truncated at `n_max`,
$\hat{b}\hat{b}^{\dagger} = 1 + \hat{b}^{\dagger}\hat{b}$ fails on the top
level, so normal ordering would change the matrix there and $\mathrm{Tr}\,\rho$
would leak.
