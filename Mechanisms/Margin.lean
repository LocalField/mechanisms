import Mathlib

/-!
# The softmax margin lemma

The familiar bound `max ≤ (1/β) log ∑ exp(βx) ≤ max + (log N)/β` is about log-sum-exp, the softmax *normaliser*. The
attention *output*
`∑ softmax(βA)_j • v_j` is governed by the score **margin**: if every other score is at least `Δ` below
`A jstar`, the weight off `jstar` is at most `(N − 1)·e^{−βΔ}` (`softmax_off_mass`), and the output is within
`(N − 1)·e^{−βΔ}·B` of `v jstar` when every `‖v_j − v_jstar‖ ≤ B` (`softmax_output_err`).

`β` absorbs any fixed scaling of the scores: for Tracr and TransformerLens, scores are divided by `√key_size`,
so `β = 1/√key_size` on the raw `q·k`.
-/

namespace Mechanisms.Margin

open Finset

variable {n : Type*} [Fintype n]

noncomputable def softmax (β : ℝ) (A : n → ℝ) (j : n) : ℝ :=
  Real.exp (β * A j) / ∑ k, Real.exp (β * A k)

theorem sum_exp_pos [Nonempty n] (β : ℝ) (A : n → ℝ) : 0 < ∑ k, Real.exp (β * A k) :=
  Finset.sum_pos (fun k _ => Real.exp_pos _) univ_nonempty

theorem softmax_nonneg (β : ℝ) (A : n → ℝ) (j : n) : 0 ≤ softmax β A j :=
  div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun k _ => (Real.exp_pos _).le)

theorem sum_softmax [Nonempty n] (β : ℝ) (A : n → ℝ) : ∑ j, softmax β A j = 1 := by
  simp only [softmax, ← Finset.sum_div]
  exact div_self (sum_exp_pos β A).ne'

theorem softmax_le_exp_neg_gap (β : ℝ) (A : n → ℝ) (j jstar : n) :
    softmax β A j ≤ Real.exp (-(β * (A jstar - A j))) := by
  have hpos : 0 < Real.exp (β * A jstar) := Real.exp_pos _
  have hle : Real.exp (β * A jstar) ≤ ∑ k, Real.exp (β * A k) :=
    Finset.single_le_sum (f := fun k => Real.exp (β * A k)) (fun k _ => (Real.exp_pos _).le)
      (Finset.mem_univ jstar)
  calc softmax β A j
      ≤ Real.exp (β * A j) / Real.exp (β * A jstar) :=
        div_le_div_of_nonneg_left (Real.exp_pos _).le hpos hle
    _ = Real.exp (-(β * (A jstar - A j))) := by
        rw [← Real.exp_sub]; congr 1; ring

theorem softmax_le_of_gap {β Δ : ℝ} (hβ : 0 ≤ β) (A : n → ℝ) {j jstar : n} (hgap : Δ ≤ A jstar - A j) :
    softmax β A j ≤ Real.exp (-(β * Δ)) :=
  (softmax_le_exp_neg_gap β A j jstar).trans (Real.exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left hgap hβ)))

/-- **Off-argmax mass.** -/
theorem softmax_off_mass [DecidableEq n] {β Δ : ℝ} (hβ : 0 ≤ β) (A : n → ℝ) (jstar : n)
    (hgap : ∀ j, j ≠ jstar → Δ ≤ A jstar - A j) :
    ∑ j ∈ univ.erase jstar, softmax β A j ≤ (Fintype.card n - 1) * Real.exp (-(β * Δ)) := by
  calc ∑ j ∈ univ.erase jstar, softmax β A j
      ≤ ∑ _j ∈ univ.erase jstar, Real.exp (-(β * Δ)) :=
        Finset.sum_le_sum fun j hj => softmax_le_of_gap hβ A (hgap j (Finset.ne_of_mem_erase hj))
    _ = (Fintype.card n - 1) * Real.exp (-(β * Δ)) := by
        rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ,
          nsmul_eq_mul, Nat.cast_sub (Fintype.card_pos_iff.mpr ⟨jstar⟩), Nat.cast_one]

/-- **Output error.** The attention output is within `(N − 1)·e^{−βΔ}·B` of the value at the argmax. -/
theorem softmax_output_err [DecidableEq n] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {β Δ B : ℝ} (hβ : 0 ≤ β) (A : n → ℝ) (v : n → E) (jstar : n)
    (hgap : ∀ j, j ≠ jstar → Δ ≤ A jstar - A j) (hB : ∀ j, ‖v j - v jstar‖ ≤ B) :
    ‖∑ j, softmax β A j • v j - v jstar‖ ≤ (Fintype.card n - 1) * Real.exp (-(β * Δ)) * B := by
  haveI : Nonempty n := ⟨jstar⟩
  have hB0 : 0 ≤ B := le_trans (norm_nonneg _) (hB jstar)
  have hsum : ∑ j, softmax β A j • (v j - v jstar) = ∑ j, softmax β A j • v j - v jstar := by
    simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, sum_softmax, one_smul]
  have hrw : ∑ j, softmax β A j • v j - v jstar = ∑ j ∈ univ.erase jstar, softmax β A j • (v j - v jstar) := by
    rw [← hsum, ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ jstar)]
    simp
  rw [hrw]
  calc ‖∑ j ∈ univ.erase jstar, softmax β A j • (v j - v jstar)‖
      ≤ ∑ j ∈ univ.erase jstar, ‖softmax β A j • (v j - v jstar)‖ := norm_sum_le _ _
    _ ≤ ∑ j ∈ univ.erase jstar, softmax β A j * B := by
        apply Finset.sum_le_sum; intro j _
        rw [norm_smul, Real.norm_of_nonneg (softmax_nonneg β A j)]
        exact mul_le_mul_of_nonneg_left (hB j) (softmax_nonneg β A j)
    _ = (∑ j ∈ univ.erase jstar, softmax β A j) * B := by rw [Finset.sum_mul]
    _ ≤ (Fintype.card n - 1) * Real.exp (-(β * Δ)) * B :=
        mul_le_mul_of_nonneg_right (softmax_off_mass hβ A jstar hgap) hB0

end Mechanisms.Margin
