# About fockit's scope

## Small systems, exactly

fockit is for trying ideas on systems small enough to solve exactly: building
an unusual model, checking an approximation, testing an algorithm or a
circuit. Its solvers are {{ED}}, Lanczos and Arnoldi, Krylov and Chebyshev
time evolution, and {{TPQ}} states, built on scipy. It is not a
tensor-network or Monte Carlo code. Symmetries are there to push the size you
can reach.

## Abelian statistics

Each operator sends a level of its mode to at most one level, and passing
another mode costs a phase. This covers fermions, bosons, spins and abelian
anyons. It excludes non-abelian anyons, whose exchange acts on a
degenerate space, and bases of $SU(2)$ multiplets; use $S^z$ sectors instead.

## One path for every algebra

Built-in particles have no special code paths. Normal ordering, symmetry
handling and matrix construction use only the rules and the local space, so
your own particles get the same features and speed.

## Explicit, not automatic

- Products stay as written until you normal order them.
- Coefficients that cancel up to round-off are not dropped automatically:
  dropping is silent, irreversible and depends on the order of operations. You
  call `drop_zeros` with a tolerance you choose.
- A symmetry that is not one, eigenvalues that do not fit, or an operator that
  breaks the basis's symmetries raise an error rather than giving a wrong
  matrix.

One exception: `to_matrix` drops transitions that leave the basis. A check is
cheap but gives false alarms for orbits with no state in a sector.
