import Mechanisms.Compiled.Weights

/-!
# The compiled model with hard attention, checked by the kernel

Over exact integers, from the transcribed weights (`Weights.lean`), at the answer position:
* each layer-0 head attends to its highest-scoring key (hard attention; ties take the first);
* layers 1 and 2 carry no attention (checked by the exporter), so only the three MLPs follow;
* the decoded answer is the argmax of the unembedded logits.

`hard_correct`: on all 32 inputs the hard pass decodes the answer key.
`scoreGap_min`, `logitGap_min`: the margins `Real.lean` needs (raw `q·k` units, before the `1/√8` scaling).
-/

namespace Mechanisms.Compiled

/-- Row `r` of a sparse matrix, dense, length `n`. -/
def row (W : SpMat) (r n : Nat) : List Int :=
  (List.range n).map fun c => ((W.filter fun e => e.1 == r && e.2.1 == c).map (·.2.2)).sum

/-- The row vector `x` times `W`, length `n`. -/
def vecMul (x : List Int) (W : SpMat) (n : Nat) : List Int :=
  (List.range n).map fun c => ((W.filter fun e => e.2.1 == c).map fun e => e.2.2 * x.getD e.1 0).sum

def addV (a b : List Int) : List Int := List.zipWith (· + ·) a b
def dot (a b : List Int) : Int := (List.zipWith (· * ·) a b).sum
def relu (a : List Int) : List Int := a.map (max 0)

/-- Index of the first maximum. -/
def argmax (a : List Int) : Nat :=
  (a.zipIdx.foldl (fun (best : Int × Nat) (v, i) => if v > best.1 then (v, i) else best)
    ((a.headD 0), 0)).2

/-- The largest entry minus the largest of the others (0 if the maximum is tied). -/
def gap (a : List Int) : Int :=
  let i := argmax a
  let m := a.getD i 0
  let rest := (a.zipIdx.filter fun (_, j) => j != i).map (·.1)
  m - rest.foldl max (rest.headD m)

def x0 (ids : List Nat) : List (List Int) :=
  (List.range ids.length).map fun p => addV (row tokEmbed (ids.getD p 0) dModel) (row posEmbed p dModel)

def scores (X : List (List Int)) (h qp : Nat) : List Int :=
  let q := vecMul (X.getD qp []) (attnQ.getD h []) dHead
  (List.range (qp + 1)).map fun j => dot q (vecMul (X.getD j []) (attnK.getD h []) dHead)

/-- Head `h`'s contribution to the residual at `qp`, under hard attention. -/
def headHard (X : List (List Int)) (h qp : Nat) : List Int :=
  let j := argmax (scores X h qp)
  vecMul (vecMul (X.getD j []) (attnV.getD h []) dHead) (attnO.getD h []) dModel

def mlp (l : Nat) (x : List Int) : List Int :=
  vecMul (relu (vecMul x (mlpIn.getD l []) dMlp)) (mlpOut.getD l []) dModel

def residHard (ids : List Nat) : List Int :=
  let X := x0 ids
  let qp := ids.length - 1
  let a := (List.range nHeads).foldl (fun acc h => addV acc (headHard X h qp)) (X.getD qp [])
  let r1 := addV a (mlp 0 a)
  let r2 := addV r1 (mlp 1 r1)
  addV r2 (mlp 2 r2)

def logitsHard (ids : List Nat) : List Int := vecMul (residHard ids) unembed nOut

def decodeHard (ids : List Nat) : Nat := argmax (logitsHard ids)

def allCorrect : Bool := (List.zip inputs answers).all fun (ids, a) => decodeHard ids == a

/-- **The hard pass decodes the answer key on all 32 inputs.** -/
theorem hard_correct : allCorrect = true := by decide +kernel

/-- The smallest top-score gap over all inputs and heads (raw `q·k`). -/
def scoreGapMin : Int :=
  ((inputs.map fun ids => (List.range nHeads).map fun h => gap (scores (x0 ids) h (ids.length - 1))).flatten).foldl
    min 1000000

/-- The smallest top-logit gap over all inputs. -/
def logitGapMin : Int := (inputs.map fun ids => gap (logitsHard ids)).foldl min 1000000

theorem scoreGap_min : scoreGapMin = 50 := by decide +kernel

theorem logitGap_min : logitGapMin = 1 := by decide +kernel

end Mechanisms.Compiled
