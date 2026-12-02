import Journal.Support.Regret

namespace Journal
open Real MeasureTheory Filter Finset Topology
/-- The integral comparison in the final paragraph of cor:gap_independent.
It bounds the expected number of failed rounds per arm uniformly in M. -/
theorem failure_series_le {b : ℝ} (hb : 2 < b) : ∑' k, failureWeight b k ≤ 1/(b-2) := by
  let f := failureWeight b
  have hs := failure_summable hb
  have tail : Summable (fun n : ℕ => f (n+1)) := (summable_nat_add_iff 1).mpr hs
  have he : ∑' k, f k = ∑' k : ℕ, f (k+1) := by
    simpa [f,failureWeight] using (hs.sum_add_tsum_nat_add 1).symm
  change (∑' k, f k) ≤ _
  rw [he]
  apply le_of_tendsto_of_tendsto' tail.hasSum.tendsto_sum_nat tendsto_const_nhds
  intro n
  let g := fun x : ℝ => x^(1-b)
  have ant : AntitoneOn g (Set.Icc (1:ℝ) (1+n)) := by
    intro x hx y hy hxy
    exact rpow_le_rpow_of_nonpos (by linarith [hx.1]) hxy (by linarith)
  calc
    _ ≤ ∑ j ∈ range n, g (1+(j+1:ℕ)) := by
      apply sum_le_sum
      intro j _
      unfold f failureWeight g
      push_cast
      rw [show (1:ℝ)+(j+1) = ((j:ℝ)+1)+1 by ring, sub_eq_add_neg, rpow_add (by positivity),rpow_one]
      apply mul_le_mul_of_nonneg_right (by linarith) (rpow_nonneg (by positivity) _)
    _ ≤ ∫ x in (1:ℝ)..1+n, g x := ant.sum_le_integral
    _ ≤ _ := by
      dsimp [g]
      rw [integral_rpow (Or.inr ⟨by linarith, by
        rw [Set.uIcc_of_le (by linarith [Nat.cast_nonneg (α:=ℝ) n])]
        simp⟩), one_rpow]
      have hd : 0 < b-2 := by linarith
      rw [show 1-b+1 = -(b-2) by ring,div_neg,←neg_div]
      apply div_le_div_of_nonneg_right _ hd.le
      linarith [rpow_nonneg (by positivity : 0 ≤ 1+(n:ℝ)) (-(b-2))]
lemma uniform_failureBudget {b : ℝ} (hb : 2 < b) (M G : ℕ) :
    failureBudget M G b ≤ M*(2/(b-2)) := by
  have H := tsum_comp_le_tsum_of_inj (failure_summable hb) (fun k => by unfold failureWeight; positivity)
    (show Function.Injective (fun t : ℕ => M*G+t+1) by intro x y he; dsimp at he; omega)
  apply (mul_le_mul_of_nonneg_left (H.trans (failure_series_le hb))
    (by positivity : 0 ≤ 2*(M:ℝ))).trans_eq
  ring
end Journal
