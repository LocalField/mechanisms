# mechanisms

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25819273.svg)](https://doi.org/10.5281/zenodo.25819273)

Lean 4 proofs about what a transformer computes, and about what you can and cannot learn by looking at its attention.

The main result is a small transformer whose behaviour is proved, with softmax attention included: on every one of its 32
inputs, the correct answer has strictly the largest logit.

9 files, about 1,200 lines. Lean 4.35.0-rc3, Mathlib v4.35.0-rc3. No `sorry`, and no axioms beyond `propext`,
`Classical.choice` and `Quot.sound`.

## A model proved correct on all its inputs

`Compiled/`, `Margin`

The model reads `[x1, x2, cue]` and must return `x1` if the cue is `L` and `x2` if it is `R`. It has 3 layers, 4 heads and
integer weights. The weights were compiled from a short program by [Tracr](https://github.com/google-deepmind/tracr), not
learned, so the mechanism is known in advance. [experiment/](experiment/) contains the program.

| step | Lean |
|---|---|
| With hard attention (each head reads only its top-scoring position), the model answers all 32 inputs correctly. Checked by the kernel in exact integers. | `hard_correct` |
| In every head the top score leads by at least 50, and the right answer's logit leads by at least 1. | `scoreGap_min`, `logitGap_min` |
| If every other score is at least Δ below the top one, softmax attention at inverse temperature β over N positions is within (N − 1)·e^(−βΔ)·B of the top position's value, where B bounds how far the other values are from it. | `Margin.softmax_output_err` |
| So replacing hard attention by softmax cannot change any answer. | `real_decodes_all` |

**What you have to trust.** The theorem is about the weights in `Compiled/Weights.lean` and the forward pass written in
`Compiled/Real.lean`, in exact real arithmetic. It says nothing about floating-point rounding. `experiment/export_lean.py`
generates the weights file from the compiled model.

A proof that covers a model's behaviour on all its inputs is what Gross et al. call a
[compact proof](https://arxiv.org/abs/2406.11779). They work with trained models and prove lower bounds on the accuracy.
Here the model is compiled, and every answer is proved correct.

## What an attention pattern can show

`Identification`, `Windows`

An observation *determines* a property if two models that look the same under it always agree on the property. A
*collision*, two that look the same and differ, shows that it doesn't.

| result | Lean |
|---|---|
| Two heads can attend to the same positions on every input while only one of them affects the output. | `Roles.route_dup_collision` |
| When the output reads one head, patching heads one at a time finds it. | `Roles.zpatch_changes_iff` |
| When the output takes a majority over several heads, patching one at a time finds nothing, and cannot tell a head that matters from one that is never read. | `Roles.majority_collision` |
| Variable names determine a term up to renaming if no name is shadowed. With shadowing they don't. | `Binder.skeleton_determines`, `Binder.shadow_collision` |
| Along a chain of finer and finer observations, once one determines the property, all later ones do. | `Windows.determines_of_critical_le` |

## When does a readout bind the right pairs?

`Assignment`, `QuadCriterion`

A model is asked k questions, each with its own right answer among k candidates. There are three ways to score it: every
question is right; the intended matching has the largest total logit; no swap of two answers does better.

| result | Lean |
|---|---|
| Each condition implies the next. | `followed_uniqueOpt`, `uniqueOpt_twoOpt` |
| Neither implication reverses: the first fails for k = 2, the second for k = 3. So comparing answers two at a time cannot establish the matching for three or more. | `uniqueOpt_not_imp_followed`, `twoOpt_not_imp_uniqueOpt` |
| For a prompt that lists two types and asks for the first or the second, four requests separate a bias toward a type, a position or a cue word from following the cue. All four are correct exactly when the last effect is larger than four signed sums of the other three. | `QuadCriterion.followed_iff` |

These are statements about logits, and all are elementary.

## The experiment

[experiment/](experiment/) uses the same compiled model to test a patching procedure. The model contains a decoy head
that attends exactly where the real one does. The procedure sees only the weights and the inputs, and has to find the real
head and predict what changing it does. It did both, on all 384 patched pairs. This tests the procedure on a model whose answer
is known. It is not evidence about trained models.

## Build

Install [elan](https://github.com/leanprover/elan). The Mathlib cache takes about 7 GB of disk.

```
lake exe cache get
lake build
lake env lean Audit.lean
```

`Compiled/Checks.lean` takes a few minutes: the kernel evaluates the model on every input.

## Sources

- D. Lindner et al., *Tracr: Compiled Transformers as a Laboratory for Interpretability*, [2301.05062](https://arxiv.org/abs/2301.05062). The compiler.
- J. Gross et al., *Compact Proofs of Model Performance via Mechanistic Interpretability*, [2406.11779](https://arxiv.org/abs/2406.11779).
- Y. Gur-Arieh, M. Geva and A. Geiger, *Mixing Mechanisms*, [2510.06182](https://arxiv.org/abs/2510.06182). The choice of donor inputs, which separates changing where a head looks from copying the answer.
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) runs the patches.

## License

Apache-2.0. [PROVENANCE.md](PROVENANCE.md) says how this was made.

To cite it: [CITATION.cff](CITATION.cff), DOI [10.5281/zenodo.25819273](https://doi.org/10.5281/zenodo.25819273) (all versions) or
[10.5281/zenodo.25819276](https://doi.org/10.5281/zenodo.25819276) (v0.1.0).
