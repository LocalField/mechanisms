import Mathlib

/-!
# What an observation determines

An observation `W` **determines** a target `T` on a declared family `F`, up to an equivalence `r`, iff two
members of `F` with the same observation have equivalent targets. A **collision** is a pair with the same observation and
inequivalent targets. One collision proves the observation insufficient (`not_determinesOn_iff`); a finer
observation keeps every determination (`DeterminesOn.of_finer`); a smaller family keeps it too (`DeterminesOn.mono`).

Two examples:
* `Binder`: on terms without shadowing, the printed-name skeleton determines the term (`toNamed_injOn`);
  a shadowed binder is a collision for the skeleton (`shadow_collision`).
* `Roles`: attention heads. The attended position does not determine whether a head is read (`route_dup_collision`);
  single-head patches do, when one head is read (`zpatch_changes_iff`); with a redundant (majority) readout they do
  not (`majority_collision`).
-/

namespace Mechanisms.Identification

universe u v w

variable {S : Type u} {O : Type v} {X : Type w}

/-- `W` determines `T` on the family `F`, up to `r`. -/
def DeterminesOn (F : Set S) (W : S → O) (T : S → X) (r : Setoid X) : Prop :=
  ∀ s ∈ F, ∀ s' ∈ F, W s = W s' → r (T s) (T s')

/-- A collision in `F`: the same observation, inequivalent targets. -/
def Collision (F : Set S) (W : S → O) (T : S → X) (r : Setoid X) (s s' : S) : Prop :=
  s ∈ F ∧ s' ∈ F ∧ W s = W s' ∧ ¬ r (T s) (T s')

/-- An observation is insufficient on `F` iff `F` contains a collision. -/
theorem not_determinesOn_iff (F : Set S) (W : S → O) (T : S → X) (r : Setoid X) :
    ¬ DeterminesOn F W T r ↔ ∃ s s', Collision F W T r s s' := by
  simp only [DeterminesOn, Collision, not_forall, exists_prop]
  constructor
  · rintro ⟨s, hs, s', hs', hw, hr⟩; exact ⟨s, s', hs, hs', hw, hr⟩
  · rintro ⟨s, s', hs, hs', hw, hr⟩; exact ⟨s, hs, s', hs', hw, hr⟩

/-- `W'` is finer than `W`: equal `W'`-observations force equal `W`-observations. -/
def Finer {O' : Type*} (W' : S → O') (W : S → O) : Prop :=
  ∀ s s', W' s = W' s' → W s = W s'

theorem DeterminesOn.of_finer {O' : Type*} {F : Set S} {W : S → O} {T : S → X} {r : Setoid X}
    (h : DeterminesOn F W T r) {W' : S → O'} (hf : Finer W' W) : DeterminesOn F W' T r :=
  fun s hs s' hs' hw => h s hs s' hs' (hf s s' hw)

theorem DeterminesOn.mono {F G : Set S} {W : S → O} {T : S → X} {r : Setoid X}
    (h : DeterminesOn F W T r) (hGF : G ⊆ F) : DeterminesOn G W T r :=
  fun s hs s' hs' hw => h s (hGF hs) s' (hGF hs') hw

/-- An injective observation determines every target on every family. So "the observation determines the target" says
something only once the observation, and what it leaves out, are named. -/
theorem determinesOn_of_injective {F : Set S} {W : S → O} (hW : Function.Injective W) (T : S → X)
    (r : Setoid X) : DeterminesOn F W T r :=
  fun s _ s' _ hw => by rw [hW hw]

/-! ## Binders: renaming and rebinding -/

namespace Binder

/-- Locally nameless terms: bound variables are de Bruijn indices; a binder's name is a hint only. -/
inductive Tm
  | var : String → Tm
  | bvar : ℕ → Tm
  | app : Tm → Tm → Tm
  | lam : String → Tm → Tm
  deriving DecidableEq

/-- Terms with names only (what a printer shows, with no disambiguation). -/
inductive NTm
  | var : String → NTm
  | app : NTm → NTm → NTm
  | lam : String → NTm → NTm
  deriving DecidableEq

/-- Erase binder names: two terms are α-equivalent iff their erasures are equal. -/
def erase : Tm → Tm
  | .var x => .var x
  | .bvar i => .bvar i
  | .app f a => .app (erase f) (erase a)
  | .lam _ b => .lam "" (erase b)

/-- α-equivalence. -/
def alpha : Setoid Tm := Setoid.ker erase

/-- The printed-name skeleton: each bound variable shows its binder's name. -/
def toNamed (ctx : List String) : Tm → NTm
  | .var x => .var x
  | .bvar i => .var (ctx.getD i "?")
  | .app f a => .app (toNamed ctx f) (toNamed ctx a)
  | .lam n b => .lam n (toNamed (n :: ctx) b)

/-- **Renaming is invisible to the target**: renaming a binder keeps the α-class. -/
theorem rename_alpha (n m : String) (b : Tm) : alpha (.lam n b) (.lam m b) := by
  show erase (.lam n b) = erase (.lam m b)
  simp [erase]

/-- No shadowing: every binder's name is fresh for its scope, free names avoid bound ones, indices are in scope. -/
def Good : List String → Tm → Prop
  | ctx, .var x => x ∉ ctx
  | ctx, .bvar i => i < ctx.length
  | ctx, .app f a => Good ctx f ∧ Good ctx a
  | ctx, .lam n b => n ∉ ctx ∧ Good (n :: ctx) b

theorem toNamed_inj (t : Tm) :
    ∀ (ctx : List String) (t' : Tm), ctx.Nodup → Good ctx t → Good ctx t' →
      toNamed ctx t = toNamed ctx t' → t = t' := by
  induction t with
  | var x =>
    intro ctx t' _ hg hg' h
    cases t' with
    | var y => simp [toNamed] at h; rw [h]
    | bvar j =>
      simp only [Good] at hg hg'
      simp only [toNamed, NTm.var.injEq] at h
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hg', Option.getD_some] at h
      exact absurd (h ▸ List.getElem_mem hg') hg
    | app _ _ => simp [toNamed] at h
    | lam _ _ => simp [toNamed] at h
  | bvar i =>
    intro ctx t' hnd hg hg' h
    cases t' with
    | var y =>
      simp only [Good] at hg hg'
      simp only [toNamed, NTm.var.injEq] at h
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hg, Option.getD_some] at h
      exact absurd (h ▸ List.getElem_mem hg) hg'
    | bvar j =>
      simp only [Good] at hg hg'
      simp only [toNamed, NTm.var.injEq] at h
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hg, Option.getD_some,
        List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hg', Option.getD_some] at h
      rw [(hnd.getElem_inj_iff).mp h]
    | app _ _ => simp [toNamed] at h
    | lam _ _ => simp [toNamed] at h
  | app f a ihf iha =>
    intro ctx t' hnd hg hg' h
    cases t' with
    | app f' a' =>
      simp only [toNamed, NTm.app.injEq] at h
      rw [ihf ctx f' hnd hg.1 hg'.1 h.1, iha ctx a' hnd hg.2 hg'.2 h.2]
    | _ => simp [toNamed] at h
  | lam n b ih =>
    intro ctx t' hnd hg hg' h
    cases t' with
    | lam n' b' =>
      simp only [toNamed, NTm.lam.injEq] at h
      obtain ⟨rfl, hb⟩ := h
      rw [ih (n :: ctx) b' (List.nodup_cons.mpr ⟨hg.1, hnd⟩) hg.2 hg'.2 hb]
    | _ => simp [toNamed] at h

/-- **Positive certificate.** Without shadowing, the printed-name skeleton determines the term, hence its
α-class. -/
theorem skeleton_determines :
    DeterminesOn {t | Good [] t} (toNamed []) id alpha :=
  fun _ hs _ hs' hw => by rw [toNamed_inj _ [] _ List.nodup_nil hs hs' hw]

/-- `∀ x, ∀ x, P x` with the body's `x` bound to the inner binder. -/
def shadowInner : Tm := .lam "x" (.lam "x" (.app (.var "P") (.bvar 0)))

/-- The same printed text, with the body's `x` bound to the outer binder. -/
def shadowOuter : Tm := .lam "x" (.lam "x" (.app (.var "P") (.bvar 1)))

/-- **The limit.** A shadowed binder is a collision for the skeleton: the same printed text, different
statements. Rebinding is invisible to printed names. -/
theorem shadow_collision :
    Collision Set.univ (toNamed []) id alpha shadowInner shadowOuter := by
  refine ⟨trivial, trivial, by decide, ?_⟩
  show ¬ erase shadowInner = erase shadowOuter
  decide

theorem skeleton_not_determines : ¬ DeterminesOn Set.univ (toNamed []) id alpha :=
  (not_determinesOn_iff _ _ _ _).mpr ⟨_, _, shadow_collision⟩

end Binder

/-! ## Roles of attention heads (hard attention) -/

namespace Roles

variable {Pos Tok : Type*}

/-- A model in the family: `n` heads, each a hard selector from the cue token to the attended position, and a
readout of the heads' values. -/
structure Model (n : ℕ) (Pos Tok : Type*) where
  sel : Fin n → Tok → Pos
  readout : (Fin n → Tok) → Tok

/-- Head values on input `x` with cue `c`. -/
def heads {n : ℕ} (M : Model n Pos Tok) (x : Pos → Tok) (c : Tok) : Fin n → Tok :=
  fun j => x (M.sel j c)

def output {n : ℕ} (M : Model n Pos Tok) (x : Pos → Tok) (c : Tok) : Tok :=
  M.readout (heads M x c)

/-- Patch the values of the heads in `K` with a donor's values (`K = {k}`: the z-patch). -/
def patch {n : ℕ} (M : Model n Pos Tok) (K : Finset (Fin n))
    (x : Pos → Tok) (c : Tok) (x' : Pos → Tok) (c' : Tok) : Tok :=
  M.readout fun j => if j ∈ K then heads M x' c' j else heads M x c j

/-- Observation W₁: the attended position, as a function of the cue. -/
def W1 {n : ℕ} (M : Model n Pos Tok) (k : Fin n) : Tok → Pos := M.sel k

/-- Some single-head patch of `k` changes the output. -/
def singleEffect {n : ℕ} (M : Model n Pos Tok) (k : Fin n) : Prop :=
  ∃ x c x' c', patch M {k} x c x' c' ≠ output M x c

/-- Some patch of a set containing `k` changes the output, and removing `k` from that set does not: `k` matters. -/
def jointlyRelevant {n : ℕ} (M : Model n Pos Tok) (k : Fin n) : Prop :=
  ∃ K x c x' c', k ∈ K ∧ patch M K x c x' c' ≠ output M x c ∧
    patch M (K.erase k) x c x' c' = output M x c

/-- The single-reader family: the readout is head `r`'s value. -/
def reader {n : ℕ} (sel : Fin n → Tok → Pos) (r : Fin n) : Model n Pos Tok := ⟨sel, fun v => v r⟩

/-- In the single-reader family a single-head patch changes the output iff it patches the reader (given two
distinct tokens and any input). -/
theorem zpatch_changes_iff {n : ℕ} (sel : Fin n → Tok → Pos) (r k : Fin n) (a b : Tok) (hab : a ≠ b) :
    singleEffect (reader sel r) k ↔ k = r := by
  constructor
  · rintro ⟨x, c, x', c', h⟩
    by_contra hk
    apply h
    simp [patch, output, reader, heads, Finset.mem_singleton, Ne.symm hk]
  · rintro rfl
    refine ⟨fun _ => a, a, fun _ => b, a, ?_⟩
    simp [patch, output, reader, heads, hab.symm]

/-- **Attention patterns do not show which head is read.** A route head and a duplicate with the same selector: W₁ agrees,
but only the route head is read. -/
theorem route_dup_collision {n : ℕ} (sel : Fin n → Tok → Pos) (route dup : Fin n) (hrd : route ≠ dup)
    (hsel : sel route = sel dup) (a b : Tok) (hab : a ≠ b) :
    W1 (reader sel route) route = W1 (reader sel route) dup ∧
      singleEffect (reader sel route) route ∧ ¬ singleEffect (reader sel route) dup := by
  refine ⟨hsel, (zpatch_changes_iff sel route route a b hab).mpr rfl, ?_⟩
  rw [zpatch_changes_iff sel route dup a b hab]
  exact Ne.symm hrd

/-- Majority of three. -/
def maj3 [DecidableEq Tok] (p q s : Tok) : Tok := if p = q then p else s

/-- Two readouts over four route heads with one selector: A reads heads 0, 1, 2 by majority; B reads 1, 2, 3. -/
def majA [DecidableEq Tok] (sel : Tok → Pos) : Model 4 Pos Tok := ⟨fun _ => sel, fun v => maj3 (v 0) (v 1) (v 2)⟩
def majB [DecidableEq Tok] (sel : Tok → Pos) : Model 4 Pos Tok := ⟨fun _ => sel, fun v => maj3 (v 1) (v 2) (v 3)⟩

theorem maj3_single [DecidableEq Tok] (v d : Tok) :
    maj3 d v v = v ∧ maj3 v d v = v ∧ maj3 v v d = v := by
  refine ⟨?_, ?_, ?_⟩ <;> unfold maj3 <;> split_ifs <;> simp_all

/-- No single-head patch changes either readout: all four heads share one selector, so every head reads the same
value, and a majority of three survives any one change. -/
theorem maj_no_single [DecidableEq Tok] (sel : Tok → Pos) (k : Fin 4) :
    ¬ singleEffect (majA sel) k ∧ ¬ singleEffect (majB sel) k := by
  constructor <;> rintro ⟨x, c, x', c', h⟩ <;> apply h <;>
    fin_cases k <;> simp [patch, output, majA, majB, heads, maj3_single]

/-- But head 0 matters to A (patch {0, 1}) and not to B (B never reads it). -/
theorem maj_head0 [DecidableEq Tok] (sel : Tok → Pos) (a b : Tok) (hab : a ≠ b) :
    jointlyRelevant (majA sel) 0 ∧ ¬ jointlyRelevant (majB sel) 0 := by
  constructor
  · refine ⟨{0, 1}, fun _ => a, a, fun _ => b, a, by simp, ?_, ?_⟩
    · simp [patch, output, majA, heads, maj3, hab.symm]
    · have : ({0, 1} : Finset (Fin 4)).erase 0 = {1} := by decide
      rw [this]; simp [patch, output, majA, heads, maj3]
  · rintro ⟨K, x, c, x', c', _, h1, h2⟩
    apply h1
    rw [← h2]
    simp only [patch, majB]
    congr 1 <;> simp [Finset.mem_erase]

/-- **The defeater for single-head patches.** With the observation (W₁, single-head patch effects), the
majority readouts A and B are a collision for "head 0 matters". -/
theorem majority_collision [DecidableEq Tok] (sel : Tok → Pos) (a b : Tok) (hab : a ≠ b) :
    W1 (majA sel) 0 = W1 (majB sel) 0 ∧
      (singleEffect (majA sel) 0 ↔ singleEffect (majB sel) 0) ∧
      jointlyRelevant (majA sel) 0 ∧ ¬ jointlyRelevant (majB sel) 0 :=
  ⟨rfl, ⟨fun h => absurd h (maj_no_single sel 0).1, fun h => absurd h (maj_no_single sel 0).2⟩,
    (maj_head0 sel a b hab).1, (maj_head0 sel a b hab).2⟩

end Roles

end Mechanisms.Identification
