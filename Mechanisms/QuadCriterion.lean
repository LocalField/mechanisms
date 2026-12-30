import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# When does a readout follow a cue?

A prompt lists two types and asks for the first or the second. The answer can follow the cue, or it can come from a bias
toward one type, one list position or one cue word. Four requests separate these.

For one type pair `{a, b}` and a fixed readout with logits `l`, let `δ = l_b − l_a` on the four requests:

* `d1 = δ(list a,b; cue "first")`,  intended `a` (correct iff `d1 < 0`);
* `d2 = δ(list a,b; cue "second")`, intended `b` (correct iff `0 < d2`);
* `d3 = δ(list b,a; cue "first")`,  intended `b` (correct iff `0 < d3`);
* `d4 = δ(list b,a; cue "second")`, intended `a` (correct iff `d4 < 0`).

Factorial coordinates: `m` (type bias toward `b`), `o` (preference for the second-listed type; `o < 0` is a
first-listed, i.e. lexical, preference), `c` (the cue word's effect toward `b` whatever the order), `i` (the
cue × order interaction: the preference for the intended type, the binding signal).

* `decomp_exists`, `decomp_unique`: every `(d1, d2, d3, d4)` has exactly one such decomposition.
* `followed_iff`: all four correct ⟺ `i` beats four signed combinations of `m`, `o`, `c`.
* `directional_iff`: the cued type gains in both list orders ⟺ `|c| < i` (bias and position play no part).
* `followed_imp_directional`.
* `additive_neither`: with no cue × order interaction (`δ` additive in list and cue) `i = 0`, so the readout is
  neither all correct nor directional on these four requests.
-/

namespace Mechanisms.QuadCriterion

theorem decomp_exists (d1 d2 d3 d4 : ℝ) :
    d1 = (d1+d2+d3+d4)/4 + (d1+d2-d3-d4)/4 - (-d1+d2-d3+d4)/4 - (-d1+d2+d3-d4)/4 ∧
    d2 = (d1+d2+d3+d4)/4 + (d1+d2-d3-d4)/4 + (-d1+d2-d3+d4)/4 + (-d1+d2+d3-d4)/4 ∧
    d3 = (d1+d2+d3+d4)/4 - (d1+d2-d3-d4)/4 - (-d1+d2-d3+d4)/4 + (-d1+d2+d3-d4)/4 ∧
    d4 = (d1+d2+d3+d4)/4 - (d1+d2-d3-d4)/4 + (-d1+d2-d3+d4)/4 - (-d1+d2+d3-d4)/4 :=
  ⟨by ring, by ring, by ring, by ring⟩

theorem decomp_unique (d1 d2 d3 d4 m o c i : ℝ)
    (h1 : d1 = m + o - c - i) (h2 : d2 = m + o + c + i)
    (h3 : d3 = m - o - c + i) (h4 : d4 = m - o + c - i) :
    m = (d1+d2+d3+d4)/4 ∧ o = (d1+d2-d3-d4)/4 ∧ c = (-d1+d2-d3+d4)/4 ∧ i = (-d1+d2+d3-d4)/4 :=
  ⟨by linarith, by linarith, by linarith, by linarith⟩

/-- All four correct ⟺ the interaction beats four signed combinations of bias, position and cue word. -/
theorem followed_iff (m o c i : ℝ) :
    (m + o - c - i < 0 ∧ 0 < m + o + c + i ∧ 0 < m - o - c + i ∧ m - o + c - i < 0) ↔
    (m + o - c < i ∧ -m - o - c < i ∧ -m + o + c < i ∧ m - o + c < i) := by
  constructor
  · rintro ⟨h1, h2, h3, h4⟩; exact ⟨by linarith, by linarith, by linarith, by linarith⟩
  · rintro ⟨h1, h2, h3, h4⟩; exact ⟨by linarith, by linarith, by linarith, by linarith⟩

/-- Directional (the cued type gains in both list orders) ⟺ the interaction beats the cue-word effect alone. -/
theorem directional_iff (m o c i : ℝ) :
    (0 < (m + o + c + i) - (m + o - c - i) ∧ 0 < (m - o - c + i) - (m - o + c - i)) ↔ |c| < i := by
  rw [abs_lt]
  constructor
  · rintro ⟨h1, h2⟩; exact ⟨by linarith, by linarith⟩
  · rintro ⟨h1, h2⟩; exact ⟨by linarith, by linarith⟩

theorem followed_imp_directional (m o c i : ℝ)
    (h : m + o - c - i < 0 ∧ 0 < m + o + c + i ∧ 0 < m - o - c + i ∧ m - o + c - i < 0) :
    |c| < i := by
  obtain ⟨h1, h2, h3, h4⟩ := h
  rw [abs_lt]
  exact ⟨by linarith, by linarith⟩

/-- No cue × order interaction (`δ` additive in list and cue) ⇒ `i = 0`, and the four requests are neither all correct
nor directional. -/
theorem additive_neither (fab fba g1 g2 : ℝ) :
    (-(fab + g1) + (fab + g2) + (fba + g1) - (fba + g2)) / 4 = 0 ∧
    ¬ (fab + g1 < 0 ∧ 0 < fab + g2 ∧ 0 < fba + g1 ∧ fba + g2 < 0) ∧
    ¬ (0 < (fab + g2) - (fab + g1) ∧ 0 < (fba + g1) - (fba + g2)) := by
  refine ⟨by ring, ?_, ?_⟩
  · rintro ⟨h1, h2, h3, h4⟩; linarith
  · rintro ⟨h1, h2⟩; linarith

end Mechanisms.QuadCriterion
