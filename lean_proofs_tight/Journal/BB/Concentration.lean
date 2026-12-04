import Journal.BB.Model

namespace Journal.BB
open MeasureTheory ProbabilityTheory Finset Real Filter Topology
noncomputable section
variable {Ω ι : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

omit [IsProbabilityMeasure P] in
lemma Model.reward_unit (E : Model ι Ω P) (i : ι) (j : ℕ) :
    ∀ᵐ ω ∂P, E.reward i j ω ∈ Set.Icc (0:ℝ) 1 := by
  filter_upwards [E.bernoulli i j] with ω H
  rcases H with H|H <;> simp [H]

lemma Model.centered_mgf (E : Model ι Ω P) (i : ι) (j : ℕ) :
    HasSubgaussianMGF (fun ω => E.reward i j ω - E.μ i) (1/4) P := by
  rw [← E.expectation i j]
  convert hasSubgaussianMGF_of_mem_Icc (E.measurable i j).aemeasurable (E.reward_unit i j) using 1
  norm_num

/-- The subgaussian estimate also applies to an increment between two
deterministic prefix lengths. -/
theorem sum_tail (E : Model ι Ω P) (i : ι) (s : Finset ℕ) {x : ℝ} (hx : 0 ≤ x) :
    P.real {ω | x ≤ ∑ j ∈ s, (E.reward i j ω - E.μ i)} ≤ exp (-2*x^2/s.card) ∧
    P.real {ω | x ≤ -(∑ j ∈ s, (E.reward i j ω - E.μ i))} ≤ exp (-2*x^2/s.card) := by
  let S := fun ω => ∑ j ∈ s, (E.reward i j ω - E.μ i)
  have ind := (E.independent i).comp (fun _ x => x-E.μ i) (fun _ => measurable_id.sub_const _)
  have H : HasSubgaussianMGF S (s.card • (1/4:NNReal)) P := by
    simpa [S] using HasSubgaussianMGF.sum_of_iIndepFun ind (s:=s)
      (c := fun _ => (1/4:NNReal)) (fun j _ => E.centered_mgf i j)
  have up := H.measure_ge_le hx
  have low := H.neg.measure_ge_le hx
  have iden : -(x^2) / (2*((s.card:ℝ)*(1/4))) = -2*x^2/s.card := by ring
  simp only [nsmul_eq_mul, NNReal.coe_mul, NNReal.coe_natCast, NNReal.coe_div,
    NNReal.coe_one, NNReal.coe_ofNat, Pi.neg_apply] at up low
  rw [iden] at up low
  exact ⟨up,low⟩

/-- Fixed observation count, before any substitution of a random count. -/
theorem prefix_tail (E : Model ι Ω P) (i : ι) (m : ℕ) (hm : 0 < m)
    (d : ℝ) (hd : 0 ≤ d) :
    P.real {ω | d < average (E.reward i) m ω - E.μ i} ≤ exp (-2*m*d^2) ∧
    P.real {ω | d < E.μ i - average (E.reward i) m ω} ≤ exp (-2*m*d^2) := by
  let S := fun ω => ∑ j ∈ range m, (E.reward i j ω - E.μ i)
  have ind := (E.independent i).comp (fun _ x => x-E.μ i) (fun _ => measurable_id.sub_const _)
  have H : HasSubgaussianMGF S (m • (1/4:NNReal)) P := by
    simpa [S] using HasSubgaussianMGF.sum_of_iIndepFun ind (s:=range m)
      (c := fun _ => (1/4:NNReal)) (fun j _ => E.centered_mgf i j)
  have mp : (0:ℝ) < m := by exact_mod_cast hm
  have he (ω) : average (E.reward i) m ω - E.μ i = S ω / m := by
    simp [S, average, sum_sub_distrib]; field_simp
  have up := H.measure_ge_le (mul_nonneg mp.le hd)
  have low := H.neg.measure_ge_le (mul_nonneg mp.le hd)
  simp only [nsmul_eq_mul, NNReal.coe_mul, NNReal.coe_natCast, NNReal.coe_div,
    NNReal.coe_one, NNReal.coe_ofNat, Pi.neg_apply] at up low
  have iden : -((m:ℝ)*d)^2 / (2*(m*(1/4:ℝ))) = -2*m*d^2 := by field_simp; ring
  rw [iden] at up low
  constructor
  · apply (measureReal_mono (μ:=P) ?_).trans up
    intro ω hw
    change d < _ at hw
    rw [he,lt_div_iff₀ mp] at hw
    change _ ≤ S ω
    linarith
  · apply (measureReal_mono (μ:=P) ?_).trans low
    intro ω hw
    change d < _ at hw
    have hh : average (E.reward i) m ω - E.μ i < -d := by linarith
    rw [he,div_lt_iff₀ mp] at hh
    change _ ≤ -S ω
    linarith

end
end Journal.BB
