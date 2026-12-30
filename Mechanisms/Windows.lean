import Mathlib
import Mechanisms.Identification

/-!
# Refining an observation

A window is an observation in the sense of `Identification`. What is refined is the **observation**, not the target: a
chain of windows `W r`, each finer than the last, over a fixed family and a fixed target.

* `critical`: along a chain that eventually determines the target, the first window that does; every later window
  determines it too (`determines_of_critical_le`).
* The approximate version (`EpsDeterminesOn`): within a class of `W`, targets lie within `ε`. If a window is finer
  than every `W r` and `ε r → 0`, it determines the target exactly (`determines_of_eps_tendsto`).
* An injective window determines everything (`Identification.determinesOn_of_injective`). So a chain that ends in a
  determination says nothing until its windows are named.
-/

namespace Mechanisms.Windows

open Mechanisms.Identification Filter

universe u v w

variable {S : Type u} {O : Type v} {X : Type w}

/-- A chain of windows, each finer than the one before. -/
structure Chain (S : Type u) (O : Type v) where
  W : ℕ → S → O
  finer : ∀ r, Finer (W (r + 1)) (W r)

theorem Chain.finer_of_le (c : Chain S O) {r r' : ℕ} (h : r ≤ r') : Finer (c.W r') (c.W r) := by
  induction h with
  | refl => exact fun _ _ h => h
  | step _ ih => exact fun s s' hs => ih s s' (c.finer _ s s' hs)

open Classical in
/-- The critical window: the first that determines the target. -/
noncomputable def critical (c : Chain S O) (F : Set S) (T : S → X) (rel : Setoid X)
    (h : ∃ r, DeterminesOn F (c.W r) T rel) : ℕ :=
  Nat.find h

theorem determines_of_critical_le (c : Chain S O) (F : Set S) (T : S → X) (rel : Setoid X)
    (h : ∃ r, DeterminesOn F (c.W r) T rel) {r : ℕ} (hr : critical c F T rel h ≤ r) :
    DeterminesOn F (c.W r) T rel := by
  classical
  exact (Nat.find_spec h).of_finer (c.finer_of_le hr)

theorem not_determines_of_lt_critical (c : Chain S O) (F : Set S) (T : S → X) (rel : Setoid X)
    (h : ∃ r, DeterminesOn F (c.W r) T rel) {r : ℕ} (hr : r < critical c F T rel h) :
    ¬ DeterminesOn F (c.W r) T rel := by
  classical
  exact Nat.find_min h hr

/-- Within a class of `W`, targets lie within `ε`. -/
def EpsDeterminesOn [PseudoMetricSpace X] (F : Set S) (W : S → O) (T : S → X) (ε : ℝ) : Prop :=
  ∀ s ∈ F, ∀ s' ∈ F, W s = W s' → dist (T s) (T s') ≤ ε

/-- **Squeeze.** A window finer than every `W r`, with tolerances tending to `0`, determines the
target exactly. -/
theorem determines_of_eps_tendsto {O' : Type*} [MetricSpace X] {F : Set S} {W : ℕ → S → O} {T : S → X}
    {ε : ℕ → ℝ} (hε : Tendsto ε atTop (nhds 0)) (hW : ∀ r, EpsDeterminesOn F (W r) T (ε r))
    {Winf : S → O'} (hinf : ∀ r, Finer Winf (W r)) : DeterminesOn F Winf T ⊥ := by
  intro s hs s' hs' hw
  have hle : ∀ r, dist (T s) (T s') ≤ ε r := fun r => hW r s hs s' hs' (hinf r s s' hw)
  have h0 : dist (T s) (T s') ≤ 0 := ge_of_tendsto' hε hle
  exact dist_le_zero.mp h0

end Mechanisms.Windows
