# Writing documentation

The docs follow [Diátaxis](https://diataxis.fr/): every page is exactly one of
tutorial, how-to guide, explanation or reference. Don't mix them on one page.

| Type        | Folder               | Reader is…           | Page answers…        |
| ----------- | -------------------- | -------------------- | -------------------- |
| Tutorial    | `docs/tutorials/`    | learning, guided     | "Teach me."          |
| How-to      | `docs/how-to/`       | working, competent   | "How do I do X?"     |
| Explanation | `docs/explanations/` | studying, reflecting | "Why is it so?"      |
| Reference   | `docs/api/`          | looking something up | "What exactly is it?" |

## Every page

- The reader is a condensed-matter physicist. Use the notation and physics they
  know ($\hat{c}^{\dagger}_{i\sigma}$, symmetry sectors, momentum $k$, Bethe
  ansatz, Lindblad, ...) without explaining it. Explain only fockit.
- Be terse. One idea per paragraph. No preamble, and no "In this tutorial you
  will learn...".

## Tutorials

- Lead the reader along one fixed path: "First... Now... Notice...".
- No options or alternatives.
- End each step on a known physical result to check against (an exact formula,
  a limit, a sum rule).

## How-to guides

- Title by the physicist's goal, e.g. "Use translation and point-group
  symmetries", not by a function or class.
- Write "If you want X, do Y". Link to the reference for the full options.
- Never a walkthrough of a function or class. That belongs in the reference.

## Explanations

- Title "About ...".
- The why: design choices, trade-offs, limits.
- No steps or instructions.

## Reference

- Autodoc only. The docstrings are the reference: fix them, not `docs/api/`.
