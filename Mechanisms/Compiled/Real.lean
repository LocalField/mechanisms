import Mathlib
import Mechanisms.Compiled.Checks
import Mechanisms.Margin

/-!
# The compiled model with softmax attention decodes the answer key on all 32 inputs

**The model**, in exact real arithmetic. This is the forward pass that Tracr and TransformerLens run in floating
point (their outputs on these inputs are equal: `experiment/out/registered.checks34.json`):
* layer 0: each head attends with weights `softmax(s / √8)` over the four positions, where `s` are the exact
  integer scores `q·k` (all weights are integers), and adds `∑ⱼ wⱼ uⱼ`, with `uⱼ = xⱼ W_V W_O` (exact integers);
* layers 1 and 2 have no attention (the exporter checks it), so the answer position then passes through three
  residual ReLU MLPs and the unembedding;
* the decoded answer is the strict argmax of the real logits.

**The certificate.**
1. the kernel checks, per input, the integer facts: score gaps ≥ 50, value spreads ≤ 1, the hard logits' gap ≥ 1
   at the answer key (`checks`);
2. the margin lemma (`Margin.softmax_output_err`) bounds each head's error by `3·e^{−50/√8} ≤ 3·10⁻⁶`;
3. sup-norm Lipschitz bounds carry it through each block (factor ≤ 1 + 3·6 = 19) and the unembedding (factor 1);
4. `2 · 4 · 3·10⁻⁶ · 19³ < 1`, so the argmax cannot move: `real_decodes_all`.
-/

namespace Mechanisms.Compiled

open Finset

/-! ## Real vectors (`ℕ → ℝ`) and the integer lists they extend -/

def toR (xs : List Int) : ℕ → ℝ := fun i => ((xs.getD i 0 : ℤ) : ℝ)

noncomputable def mulR (W : SpMat) (x : ℕ → ℝ) : ℕ → ℝ :=
  fun c => ((W.filter fun e => e.2.1 == c).map fun e => (e.2.2 : ℝ) * x e.1).sum

noncomputable def reluR (x : ℕ → ℝ) : ℕ → ℝ := fun i => max 0 (x i)

noncomputable def mlpR (l : ℕ) (x : ℕ → ℝ) : ℕ → ℝ :=
  mulR (mlpOut.getD l []) (reluR (mulR (mlpIn.getD l []) x))

def Close (d : ℕ) (x y : ℕ → ℝ) (ε : ℝ) : Prop := ∀ i < d, |x i - y i| ≤ ε

theorem Close.congr_right {d : ℕ} {x y z : ℕ → ℝ} {ε : ℝ} (h : Close d x y ε) (hyz : ∀ i < d, y i = z i) :
    Close d x z ε := fun i hi => by rw [← hyz i hi]; exact h i hi

/-! ## Correspondence: the integer pass is the real pass on exact inputs -/

theorem getD_map_range {α : Type*} (n c : ℕ) (f : ℕ → α) (d : α) (hc : c < n) :
    ((List.range n).map f).getD c d = f c := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hc]; rfl

theorem toR_vecMul (xs : List Int) (W : SpMat) {n c : ℕ} (hc : c < n) :
    toR (vecMul xs W n) c = mulR W (toR xs) c := by
  simp only [toR, vecMul, mulR]
  rw [getD_map_range n c _ 0 hc, Int.cast_list_sum, List.map_map]
  congr 1
  apply List.map_congr_left
  intro e _
  simp

theorem toR_relu (xs : List Int) (i : ℕ) : toR (relu xs) i = reluR (toR xs) i := by
  simp only [toR, relu, reluR, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases xs[i]? <;> simp

theorem length_addV (a b : List Int) : (addV a b).length = min a.length b.length := by
  simp [addV]

theorem toR_addV {a b : List Int} (h : a.length = b.length) (i : ℕ) :
    toR (addV a b) i = toR a i + toR b i := by
  simp only [toR, addV, List.getD_eq_getElem?_getD, List.getElem?_zipWith]
  by_cases hi : i < a.length
  · rw [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem (h ▸ hi)]; simp
  · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]; simp

theorem mulR_congr {W : SpMat} {m : ℕ} (hrow : ∀ e ∈ W, e.1 < m) {x y : ℕ → ℝ}
    (hxy : ∀ i < m, x i = y i) (c : ℕ) : mulR W x c = mulR W y c := by
  simp only [mulR]
  congr 1
  apply List.map_congr_left
  intro e he
  rw [hxy e.1 (hrow e (List.mem_of_mem_filter he))]

theorem toR_mlp {l : ℕ} (xs : List Int) (hout : ∀ e ∈ mlpOut.getD l [], e.1 < dMlp) {i : ℕ}
    (hi : i < dModel) : toR (mlp l xs) i = mlpR l (toR xs) i := by
  simp only [mlp, mlpR]
  rw [toR_vecMul _ _ hi]
  apply mulR_congr hout
  intro r hr
  rw [toR_relu, reluR, reluR, toR_vecMul _ _ hr]

/-! ## Lipschitz bounds in the sup norm -/

theorem listSum_close (l : List (ℕ × ℕ × ℤ)) (x y : ℕ → ℝ) {ε : ℝ} (hε : 0 ≤ ε)
    (h : ∀ e ∈ l, |x e.1 - y e.1| ≤ ε) :
    |(l.map fun e => (e.2.2 : ℝ) * x e.1).sum - (l.map fun e => (e.2.2 : ℝ) * y e.1).sum|
      ≤ (((l.map fun e => |e.2.2|).sum : ℤ) : ℝ) * ε := by
  induction l with
  | nil => simp
  | cons e l ih =>
    have he := h e (by simp)
    have hl := ih (fun e' he' => h e' (by simp [he']))
    simp only [List.map_cons, List.sum_cons, Int.cast_add, Int.cast_abs]
    generalize (l.map fun e => (e.2.2 : ℝ) * x e.1).sum = A at hl ⊢
    generalize (l.map fun e => (e.2.2 : ℝ) * y e.1).sum = B at hl ⊢
    generalize (((l.map fun e => |e.2.2|).sum : ℤ) : ℝ) = C at hl ⊢
    have h1 : |(e.2.2 : ℝ) * x e.1 - (e.2.2 : ℝ) * y e.1| ≤ |(e.2.2 : ℝ)| * ε := by
      rw [← mul_sub, abs_mul]; exact mul_le_mul_of_nonneg_left he (abs_nonneg _)
    calc |(e.2.2 : ℝ) * x e.1 + A - ((e.2.2 : ℝ) * y e.1 + B)|
        = |((e.2.2 : ℝ) * x e.1 - (e.2.2 : ℝ) * y e.1) + (A - B)| := by congr 1; ring
      _ ≤ |(e.2.2 : ℝ) * x e.1 - (e.2.2 : ℝ) * y e.1| + |A - B| := abs_add_le _ _
      _ ≤ |(e.2.2 : ℝ)| * ε + C * ε := add_le_add h1 hl
      _ = (|(e.2.2 : ℝ)| + C) * ε := by ring

theorem mulR_close {W : SpMat} {m n : ℕ} {x y : ℕ → ℝ} {ε : ℝ} {C : ℤ} (hε : 0 ≤ ε)
    (hrow : ∀ e ∈ W, e.1 < m) (hC : ∀ c < n, colAbs W c ≤ C) (hxy : Close m x y ε) :
    Close n (mulR W x) (mulR W y) (C * ε) := by
  intro c hc
  have h := listSum_close (W.filter fun e => e.2.1 == c) x y hε
    (fun e he => hxy e.1 (hrow e (List.mem_of_mem_filter he)))
  refine h.trans (mul_le_mul_of_nonneg_right ?_ hε)
  exact_mod_cast hC c hc

theorem reluR_close {d : ℕ} {x y : ℕ → ℝ} {ε : ℝ} (h : Close d x y ε) : Close d (reluR x) (reluR y) ε := by
  intro i hi
  simp only [reluR]
  rw [max_comm 0 (x i), max_comm 0 (y i)]
  exact (abs_max_sub_max_le_abs _ _ _).trans (h i hi)

noncomputable def blockR (l : ℕ) (x : ℕ → ℝ) : ℕ → ℝ := fun i => x i + mlpR l x i

theorem block_close {l : ℕ} {x y : ℕ → ℝ} {ε : ℝ} (hε : 0 ≤ ε)
    (hin : ∀ e ∈ mlpIn.getD l [], e.1 < dModel) (hout : ∀ e ∈ mlpOut.getD l [], e.1 < dMlp)
    (hCin : ∀ c < dMlp, colAbs (mlpIn.getD l []) c ≤ 3) (hCout : ∀ c < dModel, colAbs (mlpOut.getD l []) c ≤ 6)
    (h : Close dModel x y ε) : Close dModel (blockR l x) (blockR l y) (ε + 6 * (3 * ε)) := by
  have h1 := mulR_close hε hin hCin h
  have h2 := mulR_close (by positivity) hout hCout (reluR_close h1)
  intro i hi
  have := h2 i hi
  push_cast at this
  simp only [blockR, mlpR]
  calc |x i + mulR (mlpOut.getD l []) (reluR (mulR (mlpIn.getD l []) x)) i -
        (y i + mulR (mlpOut.getD l []) (reluR (mulR (mlpIn.getD l []) y)) i)|
      = |(x i - y i) + (mulR (mlpOut.getD l []) (reluR (mulR (mlpIn.getD l []) x)) i -
          mulR (mlpOut.getD l []) (reluR (mulR (mlpIn.getD l []) y)) i)| := by congr 1; ring
    _ ≤ |x i - y i| + |mulR (mlpOut.getD l []) (reluR (mulR (mlpIn.getD l []) x)) i -
          mulR (mlpOut.getD l []) (reluR (mulR (mlpIn.getD l []) y)) i| := abs_add_le _ _
    _ ≤ ε + 6 * (3 * ε) := add_le_add (h i hi) this

/-! ## The real pass -/

noncomputable def β : ℝ := 1 / Real.sqrt 8

/-- Head `h` at the answer position (3): `∑ⱼ softmax(β s)ⱼ · uⱼ`. -/
noncomputable def attR (ids : List Nat) (h : ℕ) (i : ℕ) : ℝ :=
  ∑ j : Fin 4, Margin.softmax β (fun j : Fin 4 => (((scores (x0 ids) h 3).getD j 0 : ℤ) : ℝ)) j *
    toR (uval (x0 ids) h j) i

noncomputable def aR (ids : List Nat) (i : ℕ) : ℝ :=
  toR ((x0 ids).getD 3 []) i + ∑ h : Fin 4, attR ids h i

noncomputable def logitsR (ids : List Nat) : ℕ → ℝ :=
  mulR unembed (blockR 2 (blockR 1 (blockR 0 (aR ids))))

/-- The real model decodes `ans`: its logit is strictly the largest. -/
def DecodesTo (ids : List Nat) (ans : ℕ) : Prop := ∀ b < nOut, b ≠ ans → logitsR ids b < logitsR ids ans

/-! ## The exponential factor: `e^{−50/√8} ≤ 10⁻⁶` -/

theorem beta_pos : 0 < β := by unfold β; have := Real.sqrt_pos.mpr (show (0:ℝ) < 8 by norm_num); positivity

theorem beta_mul_ge : 17 ≤ β * 50 := by
  have hs : 0 < Real.sqrt 8 := Real.sqrt_pos.mpr (by norm_num)
  have h29 : Real.sqrt 8 ≤ 2.9 := by
    have h := Real.sqrt_le_sqrt (show (8:ℝ) ≤ 2.9 ^ 2 by norm_num)
    rwa [Real.sqrt_sq (by norm_num)] at h
  unfold β
  rw [div_mul_eq_mul_div, one_mul, le_div_iff₀ hs]
  nlinarith

theorem exp_factor : Real.exp (-(β * 50)) ≤ 1 / 10 ^ 6 := by
  have h1 : Real.exp (-(β * 50)) ≤ Real.exp (-17) := Real.exp_le_exp.mpr (by linarith [beta_mul_ge])
  have h17 : (10:ℝ) ^ 6 ≤ Real.exp 17 := by
    have he := Real.exp_one_gt_d9
    have hp : (2.7182818283 : ℝ) ^ 17 ≤ Real.exp 1 ^ 17 := pow_le_pow_left₀ (by norm_num) he.le 17
    rw [← Real.exp_nat_mul] at hp
    norm_num at hp
    linarith
  calc Real.exp (-(β * 50)) ≤ Real.exp (-17) := h1
    _ = (Real.exp 17)⁻¹ := Real.exp_neg 17
    _ ≤ 1 / 10 ^ 6 := by rw [one_div]; exact inv_anti₀ (by norm_num) h17

/-! ## The kernel facts, unpacked -/

theorem checks_parts {ids : List Nat} {ans : ℕ} (h : checks ids ans = true) :
    cShape ids = true ∧ (∀ h < 4, cHead ids h = true) ∧ cSum ids = true ∧ cLens ids = true ∧
      cLogits ids ans = true := by
  simp only [checks, Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩ := h
  exact ⟨h1, h2, h3, h4, h5⟩

theorem cHead_facts {ids : List Nat} {h : ℕ} (hc : cHead ids h = true) :
    js ids h < 4 ∧
    (∀ j < 4, j ≠ js ids h → 50 ≤ (scores (x0 ids) h 3).getD (js ids h) 0 - (scores (x0 ids) h 3).getD j 0) ∧
    (∀ j < 4, (uval (x0 ids) h j).length = dModel) ∧
    (∀ j < 4, ∀ i < dModel, |(uval (x0 ids) h j).getD i 0 - (uval (x0 ids) h (js ids h)).getD i 0| ≤ 1) := by
  simp only [cHead, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq, decide_eq_true_eq,
    Bool.or_eq_true] at hc
  obtain ⟨⟨⟨_, hj⟩, hg⟩, hu⟩ := hc
  exact ⟨hj, fun j hj4 hne => (hg j hj4).resolve_left hne, fun j hj4 => (hu j hj4).1,
    fun j hj4 i hi => (hu j hj4).2 i hi⟩

theorem mat_facts :
    (∀ l < 3, (∀ e ∈ mlpIn.getD l [], e.1 < dModel ∧ e.2.1 < dMlp) ∧
      (∀ e ∈ mlpOut.getD l [], e.1 < dMlp ∧ e.2.1 < dModel) ∧
      (∀ c < dMlp, colAbs (mlpIn.getD l []) c ≤ 3) ∧ (∀ c < dModel, colAbs (mlpOut.getD l []) c ≤ 6)) ∧
    (∀ e ∈ unembed, e.1 < dModel ∧ e.2.1 < nOut) ∧ (∀ c < nOut, colAbs unembed c ≤ 1) := by
  have := matChecks_true
  simp only [matChecks, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at this
  obtain ⟨⟨hl, hu⟩, hc⟩ := this
  exact ⟨fun l h => ⟨(hl l h).1.1.1, (hl l h).1.1.2, (hl l h).1.2, (hl l h).2⟩, hu, hc⟩

/-! ## The chain -/

/-- One head's error at coordinate `i`: at most `3·10⁻⁶`. -/
theorem att_err {ids : List Nat} {h : ℕ} (hc : cHead ids h = true) {i : ℕ} (hi : i < dModel) :
    |attR ids h i - toR (uval (x0 ids) h (js ids h)) i| ≤ 3 * (1 / 10 ^ 6) := by
  obtain ⟨hj, hg, -, hB⟩ := cHead_facts hc
  have key := Margin.softmax_output_err (E := ℝ) (β := β) (Δ := 50) (B := 1) beta_pos.le
    (fun j : Fin 4 => (((scores (x0 ids) h 3).getD j 0 : ℤ) : ℝ)) (fun j : Fin 4 => toR (uval (x0 ids) h j) i)
    (⟨js ids h, hj⟩ : Fin 4)
    (fun j hne => by
      have := hg j j.isLt (fun he => hne (Fin.ext he))
      dsimp only [Fin.val_mk]
      exact_mod_cast this)
    (fun j => by
      have := hB j j.isLt i hi
      simp only [toR, Real.norm_eq_abs]
      exact_mod_cast this)
  simp only [smul_eq_mul, Real.norm_eq_abs, Fintype.card_fin, mul_one] at key
  unfold attR
  calc _ ≤ ((4 : ℕ) - 1 : ℝ) * Real.exp (-(β * 50)) := key
    _ ≤ 3 * (1 / 10 ^ 6) := by
        norm_num
        linarith [exp_factor]

theorem aR_close {ids : List Nat} {ans : ℕ} (hc : checks ids ans = true) :
    Close dModel (aR ids) (toR (aHard ids)) (4 * (3 * (1 / 10 ^ 6))) := by
  obtain ⟨hs, hh, hsum, -, -⟩ := checks_parts hc
  simp only [cShape, Bool.and_eq_true, beq_iff_eq] at hs
  simp only [cSum, beq_iff_eq] at hsum
  have hlen : ∀ h < 4, (uval (x0 ids) h (js ids h)).length = dModel :=
    fun h h4 => (cHead_facts (hh h h4)).2.2.1 _ (cHead_facts (hh h h4)).1
  have L : ∀ a b : List Int, a.length = dModel → b.length = dModel → (addV a b).length = dModel := by
    intro a b ha hb; rw [length_addV, ha, hb, min_self]
  intro i hi
  have l0 := L _ _ hs.2 (hlen 0 (by norm_num))
  have l1 := L _ _ l0 (hlen 1 (by norm_num))
  have l2 := L _ _ l1 (hlen 2 (by norm_num))
  rw [hsum, toR_addV (l2.trans (hlen 3 (by norm_num)).symm), toR_addV (l1.trans (hlen 2 (by norm_num)).symm),
    toR_addV (l0.trans (hlen 1 (by norm_num)).symm), toR_addV (hs.2.trans (hlen 0 (by norm_num)).symm)]
  simp only [aR, Fin.sum_univ_four, Fin.val_zero, Fin.val_one, Fin.val_two]
  have e0 := att_err (hh 0 (by norm_num)) hi
  have e1 := att_err (hh 1 (by norm_num)) hi
  have e2 := att_err (hh 2 (by norm_num)) hi
  have e3 := att_err (hh 3 (by norm_num)) hi
  rw [abs_le] at e0 e1 e2 e3 ⊢
  constructor <;> norm_num at e0 e1 e2 e3 ⊢ <;> linarith [e0.1, e0.2, e1.1, e1.2, e2.1, e2.2, e3.1, e3.2]

noncomputable def e0 : ℝ := 4 * (3 * (1 / 10 ^ 6))
noncomputable def e1 : ℝ := e0 + 6 * (3 * e0)
noncomputable def e2 : ℝ := e1 + 6 * (3 * e1)
noncomputable def e3 : ℝ := e2 + 6 * (3 * e2)

theorem e3_lt : 2 * ((1 : ℤ) * e3) < 1 := by norm_num [e3, e2, e1, e0]

theorem logits_close {ids : List Nat} {ans : ℕ} (hc : checks ids ans = true) :
    Close nOut (logitsR ids) (toR (logitsHard ids)) ((1 : ℤ) * e3) := by
  obtain ⟨-, -, -, hl, hlog⟩ := checks_parts hc
  simp only [cLens, Bool.and_eq_true, beq_iff_eq] at hl
  obtain ⟨⟨⟨⟨⟨la, l1⟩, l2⟩, m0⟩, m1⟩, m2⟩ := hl
  simp only [cLogits, Bool.and_eq_true, beq_iff_eq] at hlog
  obtain ⟨⟨hv, -⟩, -⟩ := hlog
  obtain ⟨hM, hU, hCU⟩ := mat_facts
  have M := fun l (h : l < 3) => hM l h
  have pos : ∀ x : ℝ, 0 ≤ x → 0 ≤ x + 6 * (3 * x) := fun x hx => by positivity
  have he0 : (0:ℝ) ≤ e0 := by norm_num [e0]
  -- block 0
  have b0 := block_close he0 (fun e he => ((M 0 (by norm_num)).1 e he).1) (fun e he => ((M 0 (by norm_num)).2.1 e he).1)
    (M 0 (by norm_num)).2.2.1 (M 0 (by norm_num)).2.2.2 (aR_close hc)
  have c1 : Close dModel (blockR 0 (aR ids)) (toR (r1H ids)) e1 := by
    refine b0.congr_right fun i hi => ?_
    simp only [blockR, r1H]
    rw [toR_addV (la.trans m0.symm), toR_mlp _ (fun e he => ((M 0 (by norm_num)).2.1 e he).1) hi]
  have b1 := block_close (pos _ he0) (fun e he => ((M 1 (by norm_num)).1 e he).1)
    (fun e he => ((M 1 (by norm_num)).2.1 e he).1) (M 1 (by norm_num)).2.2.1 (M 1 (by norm_num)).2.2.2 c1
  have c2 : Close dModel (blockR 1 (blockR 0 (aR ids))) (toR (r2H ids)) e2 := by
    refine b1.congr_right fun i hi => ?_
    simp only [blockR, r2H]
    rw [toR_addV (l1.trans m1.symm), toR_mlp _ (fun e he => ((M 1 (by norm_num)).2.1 e he).1) hi]
  have b2 := block_close (pos _ (pos _ he0)) (fun e he => ((M 2 (by norm_num)).1 e he).1)
    (fun e he => ((M 2 (by norm_num)).2.1 e he).1) (M 2 (by norm_num)).2.2.1 (M 2 (by norm_num)).2.2.2 c2
  have c3 : Close dModel (blockR 2 (blockR 1 (blockR 0 (aR ids)))) (toR (r3H ids)) e3 := by
    refine b2.congr_right fun i hi => ?_
    simp only [blockR, r3H]
    rw [toR_addV (l2.trans m2.symm), toR_mlp _ (fun e he => ((M 2 (by norm_num)).2.1 e he).1) hi]
  have u := mulR_close (pos _ (pos _ (pos _ he0))) (fun e he => (hU e he).1) hCU c3
  refine u.congr_right fun b hb => ?_
  rw [← toR_vecMul _ _ hb, hv]

/-- **One input:** the kernel facts imply the real model decodes `ans`. -/
theorem decodes_of_checks {ids : List Nat} {ans : ℕ} (hc : checks ids ans = true) : DecodesTo ids ans := by
  have hch := logits_close hc
  obtain ⟨-, -, -, -, hlog⟩ := checks_parts hc
  simp only [cLogits, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    Bool.or_eq_true] at hlog
  obtain ⟨⟨-, hans⟩, hgap⟩ := hlog
  intro b hb hne
  have hg := (hgap b hb).resolve_left hne
  have h1 := hch b hb
  have h2 := hch ans hans
  have hgR : (1:ℝ) ≤ toR (logitsHard ids) ans - toR (logitsHard ids) b := by
    simp only [toR]; exact_mod_cast hg
  have hε := e3_lt
  rw [abs_le] at h1 h2
  push_cast at h1 h2 hε
  linarith [h1.1, h1.2, h2.1, h2.2]

/-- Reading entry `k` out of a check over zipped lists. Stated for arbitrary lists so that using it on the concrete
model never unfolds the model. -/
private theorem all_zip_getD {α β : Type} (f : α → β → Bool) (xs : List α) (ys : List β)
    (h : ((List.zip xs ys).all fun (x, y) => f x y) = true) {k : ℕ} (h₁ : k < xs.length) (h₂ : k < ys.length)
    (dx : α) (dy : β) : f (xs.getD k dx) (ys.getD k dy) = true := by
  have hmem : (xs[k], ys[k]) ∈ List.zip xs ys :=
    List.mem_iff_getElem.2 ⟨k, by rw [List.length_zip]; exact lt_min h₁ h₂, List.getElem_zip⟩
  rw [List.getD_eq_getElem _ _ h₁, List.getD_eq_getElem _ _ h₂]
  exact List.all_eq_true.1 h _ hmem

/-- **The softmax model decodes the answer key on all 32 inputs.** -/
theorem real_decodes_all : ∀ k < 32, DecodesTo (inputs.getD k []) (answers.getD k 0) := by
  intro k hk
  have h₁ : inputs.length = 32 := by decide
  have h₂ : answers.length = 32 := by decide
  exact decodes_of_checks
    (all_zip_getD checks inputs answers allChecks_true (h₁.symm ▸ hk) (h₂.symm ▸ hk) [] 0)

end Mechanisms.Compiled
