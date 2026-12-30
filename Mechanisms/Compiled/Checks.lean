import Mathlib
import Mechanisms.Compiled.Hard

/-!
# The integer facts behind the certificate in `Real.lean`

Per input, each a named Boolean check:
* `cShape`: four tokens; the answer position's embedding has length `dModel`;
* `cHead h`: four scores; the hard argmax `js h` beats every other key by ≥ 50 (raw `q·k`); every value vector
  `uval h j` has length `dModel` and is within 1 of `uval h (js h)` in every coordinate;
* `cSum`: the attention residual is the embedding plus the four heads' argmax values (the fold, unrolled);
* `cLens`: the residual and MLP outputs have length `dModel`;
* `cLogits ans`: the logits come from the third block; `ans < nOut`; the hard logit at `ans` beats every other
  by ≥ 1.

Matrix facts (`matChecks`): shapes and column absolute sums (3, 6, 1). Slow to check (minutes); kept in their
own file so that `Real.lean` rebuilds quickly.
-/

namespace Mechanisms.Compiled

def colAbs (W : SpMat) (c : ℕ) : ℤ := ((W.filter fun e => e.2.1 == c).map fun e => |e.2.2|).sum

def uval (X : List (List Int)) (h j : ℕ) : List Int :=
  vecMul (vecMul (X.getD j []) (attnV.getD h []) dHead) (attnO.getD h []) dModel

def js (ids : List Nat) (h : ℕ) : ℕ := argmax (scores (x0 ids) h 3)

def aHard (ids : List Nat) : List Int :=
  (List.range nHeads).foldl (fun acc h => addV acc (headHard (x0 ids) h (ids.length - 1))) ((x0 ids).getD 3 [])

def r1H (ids : List Nat) : List Int := addV (aHard ids) (mlp 0 (aHard ids))
def r2H (ids : List Nat) : List Int := addV (r1H ids) (mlp 1 (r1H ids))
def r3H (ids : List Nat) : List Int := addV (r2H ids) (mlp 2 (r2H ids))

def cShape (ids : List Nat) : Bool := ids.length == 4 && ((x0 ids).getD 3 []).length == dModel

def cHead (ids : List Nat) (h : ℕ) : Bool :=
  (scores (x0 ids) h 3).length == 4 && decide (js ids h < 4) &&
  ((List.range 4).all fun j =>
    j == js ids h || decide (50 ≤ (scores (x0 ids) h 3).getD (js ids h) 0 - (scores (x0 ids) h 3).getD j 0)) &&
  ((List.range 4).all fun j => (uval (x0 ids) h j).length == dModel &&
    (List.range dModel).all fun i => decide (|(uval (x0 ids) h j).getD i 0 - (uval (x0 ids) h (js ids h)).getD i 0| ≤ 1))

def cSum (ids : List Nat) : Bool :=
  aHard ids == addV (addV (addV (addV ((x0 ids).getD 3 []) (uval (x0 ids) 0 (js ids 0)))
    (uval (x0 ids) 1 (js ids 1))) (uval (x0 ids) 2 (js ids 2))) (uval (x0 ids) 3 (js ids 3))

def cLens (ids : List Nat) : Bool :=
  (aHard ids).length == dModel && (r1H ids).length == dModel && (r2H ids).length == dModel &&
  (mlp 0 (aHard ids)).length == dModel && (mlp 1 (r1H ids)).length == dModel && (mlp 2 (r2H ids)).length == dModel

def cLogits (ids : List Nat) (ans : ℕ) : Bool :=
  vecMul (r3H ids) unembed nOut == logitsHard ids && decide (ans < nOut) &&
  ((List.range nOut).all fun b => b == ans || decide (1 ≤ (logitsHard ids).getD ans 0 - (logitsHard ids).getD b 0))

def checks (ids : List Nat) (ans : ℕ) : Bool :=
  cShape ids && ((List.range 4).all fun h => cHead ids h) && cSum ids && cLens ids && cLogits ids ans

def allChecks : Bool := (List.zip inputs answers).all fun (ids, a) => checks ids a

/-! The 32 inputs are checked in eight blocks of four, one theorem each, elaborated one after the other: evaluating
all of them in a single kernel call needs more than 14 GB on Lean v4.35 (the kernel's cache is freed per theorem). -/

private def check : List Nat × Nat → Bool := fun (ids, a) => checks ids a

private theorem all_split {α : Type} {p : α → Bool} (n : ℕ) {l : List α}
    (h₁ : (l.take n).all p = true) (h₂ : (l.drop n).all p = true) : l.all p = true := by
  have h : (l.take n ++ l.drop n).all p = true := by rw [List.all_append, h₁, h₂]; rfl
  rwa [List.take_append_drop] at h

set_option Elab.async false

private theorem block0 : ((((List.zip inputs answers).take 16).take 8).take 4).all check = true := by decide +kernel
private theorem block1 : ((((List.zip inputs answers).take 16).take 8).drop 4).all check = true := by decide +kernel
private theorem block2 : ((((List.zip inputs answers).take 16).drop 8).take 4).all check = true := by decide +kernel
private theorem block3 : ((((List.zip inputs answers).take 16).drop 8).drop 4).all check = true := by decide +kernel
private theorem block4 : ((((List.zip inputs answers).drop 16).take 8).take 4).all check = true := by decide +kernel
private theorem block5 : ((((List.zip inputs answers).drop 16).take 8).drop 4).all check = true := by decide +kernel
private theorem block6 : ((((List.zip inputs answers).drop 16).drop 8).take 4).all check = true := by decide +kernel
private theorem block7 : ((((List.zip inputs answers).drop 16).drop 8).drop 4).all check = true := by decide +kernel

theorem allChecks_true : allChecks = true :=
  show (List.zip inputs answers).all check = true from
    all_split 16 (all_split 8 (all_split 4 block0 block1) (all_split 4 block2 block3))
      (all_split 8 (all_split 4 block4 block5) (all_split 4 block6 block7))

/-- Matrix facts: shapes and column absolute sums. -/
def matChecks : Bool :=
  (List.range 3).all (fun l =>
    ((mlpIn.getD l []).all fun e => e.1 < dModel && e.2.1 < dMlp) &&
    ((mlpOut.getD l []).all fun e => e.1 < dMlp && e.2.1 < dModel) &&
    ((List.range dMlp).all fun c => decide (colAbs (mlpIn.getD l []) c ≤ 3)) &&
    ((List.range dModel).all fun c => decide (colAbs (mlpOut.getD l []) c ≤ 6))) &&
  (unembed.all fun e => e.1 < dModel && e.2.1 < nOut) &&
  ((List.range nOut).all fun c => decide (colAbs unembed c ≤ 1))

theorem matChecks_true : matChecks = true := by decide +kernel

end Mechanisms.Compiled
