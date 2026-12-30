# Provenance

I directed the research and design of the project with the help of various AI systems for drafting, design,
implementation, critique, and proof building, with Claude AI as the main assistant.

— Brody

The proofs are checked by the Lean kernel. `Audit.lean` checks the axioms of every declaration, and CI rebuilds everything
from the pinned toolchain and Mathlib.

## Source of the files

This repository was cut from private development repositories: `2afc4e3` for everything except
`Mechanisms/QuadCriterion.lean`, which is from `bad2d91` of the private branch of
[ccm-spectral-prover](https://github.com/LocalField/ccm-spectral-prover). The development history is not included. The
comments were rewritten for this release. The code is unchanged, apart from names (`P1` is now `Compiled`, and the pairs that
refute an observation are now called collisions) and the output path in `experiment/export_lean.py`.

The results in `experiment/out/` are from the original run on 6 December 2026. The procedure and the pass conditions were fixed
before that run.
