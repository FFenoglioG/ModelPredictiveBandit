import Journal.BB.ScoreConcentration

namespace Journal.BB
open Real MeasureTheory Finset
noncomputable section
open Classical

theorem rounds_mono_time (p : ℕ → Prop) {n m : ℕ} (hm : n ≤ m) : rounds p n ≤ rounds p m := by
  unfold rounds
  exact card_le_card (filter_subset_filter _ (range_mono hm))

/-- The selected arm visits each pre-pull count at most once. -/
theorem high_pulls_le (pull high : ℕ → Prop) (G n : ℕ) :
    rounds (fun t => pull t ∧ high (G+rounds pull t)) n ≤ rounds high (G+n) := by
  have H (t : ℕ) : rounds (fun k => pull k ∧ high (G+rounds pull k)) t ≤
      rounds high (G+rounds pull t) := by
    induction t with
    | zero => simp [rounds]
    | succ t ih =>
      rw [rounds_succ,rounds_succ pull]
      by_cases hp : pull t
      · simp only [hp,true_and,if_true,←Nat.add_assoc,rounds_succ]
        omega
      · simpa [hp] using ih
  apply (H n).trans (rounds_mono_time high (Nat.add_le_add_left _ _))
  simpa [rounds] using card_filter_le (range n) pull

theorem rounds_three (pull good bad high : ℕ → Prop) (n : ℕ)
    (cover : ∀ t, pull t → good t ∨ bad t ∨ high t) :
    rounds pull n ≤ rounds (fun t => pull t ∧ good t) n + rounds bad n
      + rounds (fun t => pull t ∧ high t) n := by
  induction n with
  | zero => simp [rounds]
  | succ n ih =>
    have aug := cover n
    simp only [rounds_succ]
    by_cases hp : pull n <;> by_cases hg : good n <;>
      by_cases hb : bad n <;> by_cases hh : high n <;> simp_all <;> omega

variable {Ω ι : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

theorem high_prefix_budget (E : Model ι Ω P) (i : ι) {d : ℝ} (hd : 0 < d) (n : ℕ) :
    (∫ ω, (rounds (fun m => d < average (E.reward i) m ω-E.μ i) n : ℝ) ∂P)
      ≤ 1+1/(2*d^2) := by
  let ev (m : ℕ) := {ω | d < average (E.reward i) m ω-E.μ i}
  have me (m : ℕ) : MeasurableSet (ev m) := by
    apply measurableSet_lt measurable_const
    exact (((range m).measurable_fun_sum fun j _ => E.measurable i j).div_const _).sub_const _
  change (∫ ω, (rounds (fun m => ω ∈ ev m) n:ℝ) ∂P) ≤ _
  rw [expected_rounds ev me]
  let x := 2*d^2
  have hx : 0 < x := by dsimp [x]; positivity
  have step : exp (-x) < 1 := by rw [exp_lt_one_iff]; linarith
  have H := summable_geometric_of_lt_one (exp_pos (-x)).le step
  calc
    _ ≤ ∑ m ∈ range n, exp (-x)^m := by
      apply sum_le_sum; intro m _
      cases m with
      | zero => simpa using (measureReal_le_one (μ:=P) (s:=ev 0))
      | succ m =>
        apply (prefix_tail E i _ (Nat.succ_pos m) d hd.le).1.trans_eq
        rw [←Real.exp_nat_mul]; congr 1; dsimp [x]; ring
    _ ≤ ∑' m : ℕ, exp (-x)^m := H.sum_le_tsum _ (fun _ _ => by positivity)
    _ = (1-exp (-x))⁻¹ := tsum_geometric_of_lt_one (exp_pos _).le step
    _ ≤ _ := by
      rw [exp_neg]
      have ep := exp_pos x
      have ex := add_one_le_exp x
      have den : 0 < exp x-1 := by linarith
      have iden : (1-(exp x)⁻¹)⁻¹ = 1+1/(exp x-1) := by field_simp; ring
      rw [iden]; apply add_le_add_right
      exact one_div_le_one_div_of_le hx (by linarith)

end
end Journal.BB
