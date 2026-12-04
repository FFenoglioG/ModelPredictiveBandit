import Mathlib

namespace Journal
open Finset MeasureTheory Real
noncomputable section
open Classical in
def rounds (p : ℕ → Prop) (n : ℕ) := ((range n).filter p).card

lemma rounds_succ (p : ℕ → Prop) (n : ℕ) [DecidablePred p] :
    rounds p (n+1) = rounds p n + if p n then 1 else 0 := by
  classical
  by_cases H : p n <;> simp [rounds, range_add_one, filter_insert, H]

/-- Count good pulls separately so that a bad round can be charged only once
when the regret proof sums over arms. -/
theorem good_rounds_le (pull good : ℕ → Prop) (G n : ℕ) (b : ℝ) (hb : 0 ≤ b)
    (ht : ∀ t < n, pull t → good t → (G + rounds pull t : ℝ) ≤ b) :
    (rounds (fun t => pull t ∧ good t) n : ℝ) ≤ 1+b := by
  classical
  induction n with
  | zero => simpa [rounds] using (by linarith : (0:ℝ) ≤ 1+b)
  | succ n ih =>
    rw [rounds_succ]
    split_ifs with H
    · have hsub : rounds (fun t => pull t ∧ good t) n ≤ rounds pull n :=
        by
          unfold rounds
          apply card_le_card
          intro t ht
          simp only [mem_filter] at *
          exact ⟨ht.1,ht.2.1⟩
      have := ht n (by omega) H.1 H.2
      push_cast
      linarith [Nat.cast_nonneg (α := ℝ) G, (Nat.cast_le (α := ℝ)).mpr hsub]
    · simpa using ih (fun t h => ht t (by omega))

lemma rounds_split (pull bad : ℕ → Prop) (n : ℕ) :
    rounds pull n ≤ rounds (fun t => pull t ∧ ¬ bad t) n + rounds bad n := by
  classical
  induction n with
  | zero => simp [rounds]
  | succ n ih =>
    simp only [rounds_succ]
    by_cases hp : pull n <;> by_cases hb : bad n <;> simp [hp,hb] <;> omega

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

omit [MeasurableSpace Ω] in
lemma rounds_eq_sum (E : ℕ → Set Ω) (ω : Ω) (n : ℕ) :
    (rounds (fun t => ω ∈ E t) n : ℝ) =
    ∑ t ∈ range n, (E t).indicator (fun _ => (1:ℝ)) ω := by
  classical
  induction n with
  | zero => simp [rounds]
  | succ n ih =>
    rw [rounds_succ, Nat.cast_add, ih, sum_range_succ]
    by_cases H : ω ∈ E n <;> simp [H]

lemma rounds_integrable (E : ℕ → Set Ω) (hE : ∀ t, MeasurableSet (E t)) (n : ℕ) :
    Integrable (fun ω => (rounds (fun t => ω ∈ E t) n : ℝ)) P := by
  simp_rw [rounds_eq_sum]
  exact integrable_finset_sum _ (fun t _ => (integrable_const (1:ℝ)).indicator (hE t))

lemma expected_rounds (E : ℕ → Set Ω) (hE : ∀ t, MeasurableSet (E t)) (n : ℕ) :
    (∫ ω, (rounds (fun t => ω ∈ E t) n : ℝ) ∂P) = ∑ t ∈ range n, P.real (E t) := by
  simp_rw [rounds_eq_sum]
  rw [integral_finset_sum _ (fun t _ => (integrable_const (1:ℝ)).indicator (hE t))]
  simp [integral_indicator, hE, Measure.real]

end
end Journal
