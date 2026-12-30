import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.GroupTheory.Perm.Basic
import Mathlib.Tactic
import Mechanisms.QuadCriterion

/-!
# Binding as an assignment problem

A model is asked `k` questions, and each has its own right answer among `k` candidates. Rows are the questions (cues, or
occurrences of a variable), columns are the candidates (types, or binders). `M p q` is the logit of candidate `q` on
question `p`, and `σ` is the intended assignment. Three properties, strongest first:

* `Followed M σ`: every row's strict argmax is `σ p` (every question answered correctly);
* `UniqueOpt M σ`: `σ` is the unique maximum-weight assignment (the tropical determinant is attained only at `σ`);
* `TwoOpt M σ`: every pairwise exchange from `σ` loses.

`followed_uniqueOpt` and `uniqueOpt_twoOpt` prove the chain. Both arrows are strict: `M2` (k = 2) is uniquely
optimal but not followed; `M3` (k = 3) is 2-opt but beaten by a 3-cycle. So the **signs** of pairwise contrasts
cannot certify k-way binding for k ≥ 3.

For k = 2, `TwoOpt` in both list orders is the condition `|c| < i` of `QuadCriterion`
(`twoOpt_orders_iff_directional`, via `QuadCriterion.directional_iff`).
-/

namespace Mechanisms.Assignment

open Finset

variable {k : ℕ}

/-- The weight of an assignment. -/
def score (M : Fin k → Fin k → ℝ) (σ : Equiv.Perm (Fin k)) : ℝ := ∑ p, M p (σ p)

def Followed (M : Fin k → Fin k → ℝ) (σ : Equiv.Perm (Fin k)) : Prop :=
  ∀ p q, q ≠ σ p → M p q < M p (σ p)

def UniqueOpt (M : Fin k → Fin k → ℝ) (σ : Equiv.Perm (Fin k)) : Prop :=
  ∀ τ, τ ≠ σ → score M τ < score M σ

def TwoOpt (M : Fin k → Fin k → ℝ) (σ : Equiv.Perm (Fin k)) : Prop :=
  ∀ p q, p ≠ q → M p (σ q) + M q (σ p) < M p (σ p) + M q (σ q)

theorem followed_uniqueOpt {M : Fin k → Fin k → ℝ} {σ : Equiv.Perm (Fin k)} (h : Followed M σ) :
    UniqueOpt M σ := by
  intro τ hτ
  obtain ⟨p, hp⟩ : ∃ p, τ p ≠ σ p := by
    by_contra hc
    push_neg at hc
    exact hτ (Equiv.ext hc)
  apply Finset.sum_lt_sum
  · intro i _
    by_cases hi : τ i = σ i
    · rw [hi]
    · exact (h i (τ i) hi).le
  · exact ⟨p, mem_univ _, h p (τ p) hp⟩

theorem uniqueOpt_twoOpt {M : Fin k → Fin k → ℝ} {σ : Equiv.Perm (Fin k)} (h : UniqueOpt M σ) :
    TwoOpt M σ := by
  intro p q hpq
  have hne : σ * Equiv.swap p q ≠ σ := by
    intro he
    have h1 := congrArg (fun f : Equiv.Perm (Fin k) => f p) he
    simp only [Equiv.Perm.coe_mul, Function.comp_apply, Equiv.swap_apply_left] at h1
    exact hpq (σ.injective h1).symm
  have hlt := h _ hne
  have hd : score M (σ * Equiv.swap p q) - score M σ =
      (M p (σ q) - M p (σ p)) + (M q (σ p) - M q (σ q)) := by
    unfold score
    rw [← Finset.sum_sub_distrib]
    rw [Finset.sum_eq_add (f := fun i => M i ((σ * Equiv.swap p q) i) - M i (σ i)) p q hpq]
    · simp [Equiv.swap_apply_left, Equiv.swap_apply_right]
    · intro c _ hc
      simp [Equiv.swap_apply_of_ne_of_ne hc.1 hc.2]
    · intro h; exact absurd (mem_univ p) h
    · intro h; exact absurd (mem_univ q) h
  linarith

/-! ### Strictness -/

/-- k = 2: the identity is the unique optimal assignment (6 > 2), but row 0 prefers column 1. -/
def M2 : Fin 2 → Fin 2 → ℝ := ![![1, 2], ![0, 5]]

theorem perm_two (τ : Equiv.Perm (Fin 2)) : τ = 1 ∨ τ = Equiv.swap 0 1 := by
  revert τ; decide

theorem M2_uniqueOpt : UniqueOpt M2 1 := by
  intro τ hτ
  rcases perm_two τ with rfl | rfl
  · exact absurd rfl hτ
  · norm_num [score, M2, Fin.sum_univ_two, Equiv.swap_apply_left, Equiv.swap_apply_right]

theorem M2_not_followed : ¬ Followed M2 1 := by
  intro h
  have := h 0 1 (by decide)
  simp [M2] at this

/-- k = 3: every pairwise exchange from the identity loses, yet a 3-cycle wins. -/
def M3 : Fin 3 → Fin 3 → ℝ := ![![0, 1, -10], ![-10, 0, 1], ![1, -10, 0]]

theorem M3_twoOpt : TwoOpt M3 1 := by
  intro p q hpq
  fin_cases p <;> fin_cases q <;> simp_all [M3] <;> norm_num

theorem M3_not_uniqueOpt : ¬ UniqueOpt M3 1 := by
  intro h
  have := h (finRotate 3) (by decide)
  simp [score, M3, Fin.sum_univ_three] at this
  norm_num [finRotate_succ_apply] at this

/-- The second arrow does not reverse for k ≥ 3. -/
theorem twoOpt_not_imp_uniqueOpt : ¬ ∀ (M : Fin 3 → Fin 3 → ℝ) (σ : Equiv.Perm (Fin 3)), TwoOpt M σ → UniqueOpt M σ :=
  fun h => M3_not_uniqueOpt (h M3 1 M3_twoOpt)

/-- The first arrow does not reverse, already for k = 2. -/
theorem uniqueOpt_not_imp_followed : ¬ ∀ (M : Fin 2 → Fin 2 → ℝ) (σ : Equiv.Perm (Fin 2)), UniqueOpt M σ → Followed M σ :=
  fun h => M2_not_followed (h M2 1 M2_uniqueOpt)

/-! ### k = 2: the four-request design of `QuadCriterion`

Four requests over one type pair `{a, b}` (`QuadCriterion`'s order): 1 = (list a,b; cue first), 2 = (a,b; second),
3 = (b,a; first), 4 = (b,a; second); `la`, `lb` are the readout's logits, `δ = lb − la`. In list order a,b the
cue × type table is `ab`, intended first ↦ a, second ↦ b (the identity); in order b,a it is `ba`, intended
first ↦ b, second ↦ a (the swap). -/

def ab (la lb : Fin 4 → ℝ) : Fin 2 → Fin 2 → ℝ := ![![la 0, lb 0], ![la 1, lb 1]]
def ba (la lb : Fin 4 → ℝ) : Fin 2 → Fin 2 → ℝ := ![![la 2, lb 2], ![la 3, lb 3]]

theorem twoOpt_two {M : Fin 2 → Fin 2 → ℝ} {σ : Equiv.Perm (Fin 2)} :
    TwoOpt M σ ↔ M 0 (σ 1) + M 1 (σ 0) < M 0 (σ 0) + M 1 (σ 1) := by
  constructor
  · intro h; exact h 0 1 (by decide)
  · intro h p q hpq
    fin_cases p <;> fin_cases q
    · exact absurd rfl hpq
    · simpa using h
    · simp only [Fin.mk_one, Fin.zero_eta, Fin.isValue]; linarith
    · exact absurd rfl hpq

/-- **2-opt in both list orders ⟺ the cued type gains in both list orders** (`|c| < i`), with `c` and
`i` from `QuadCriterion`'s decomposition of `δ = lb − la`. -/
theorem twoOpt_orders_iff_directional (la lb : Fin 4 → ℝ) :
    let d1 := lb 0 - la 0; let d2 := lb 1 - la 1; let d3 := lb 2 - la 2; let d4 := lb 3 - la 3
    (TwoOpt (ab la lb) 1 ∧ TwoOpt (ba la lb) (Equiv.swap 0 1)) ↔
      |(-d1 + d2 - d3 + d4) / 4| < (-d1 + d2 + d3 - d4) / 4 := by
  intro d1 d2 d3 d4
  rw [← Mechanisms.QuadCriterion.directional_iff ((d1+d2+d3+d4)/4) ((d1+d2-d3-d4)/4)]
  rw [twoOpt_two, twoOpt_two]
  simp only [ab, ba, Equiv.Perm.one_apply, Equiv.swap_apply_left, Equiv.swap_apply_right,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
  simp only [d1, d2, d3, d4]
  constructor
  · rintro ⟨h1, h2⟩; constructor <;> linarith
  · rintro ⟨h1, h2⟩; constructor <;> linarith

end Mechanisms.Assignment
