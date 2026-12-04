import Journal.BB.Asymptotic

namespace Journal.BB
open Real Filter Topology Finset
noncomputable section

/-- The minimum exploration coefficient in cor:bb_num_c is attained. -/
theorem coefficient_minimum :
    IsLeast {x : ℝ | ∃ c : ℝ, 1/sqrt 2 ≤ c ∧ x = c^2} (1/2) := by
  have hs : (1/sqrt 2)^2 = (1/2:ℝ) := by rw [div_pow, sq_sqrt (by norm_num)]; norm_num
  refine ⟨⟨1/sqrt 2, le_rfl, hs.symm⟩, ?_⟩
  rintro _ ⟨c, hc, rfl⟩
  rw [← hs]
  exact pow_le_pow_left₀ (by positivity) hc 2

/-- A strictly supercritical choice gives slack on both sides of c². -/
theorem finite_tuning (h : ℕ) {ε : ℝ} (hε : 0 < ε) :
    ∃ (G : ℕ) (c : ℝ), (h:ℝ)/2 < G ∧ 1/sqrt 2 < c ∧ c^2 < 1/2+ε := by
  refine ⟨h+1, sqrt (1/2+ε/2), ?_, ?_, ?_⟩
  · push_cast; linarith [Nat.cast_nonneg (α:=ℝ) h]
  · have hs : 1/sqrt 2 = sqrt (1/2:ℝ) := by rw [sqrt_div (by norm_num), sqrt_one]
    rw [hs]; apply sqrt_lt_sqrt (by norm_num); linarith
  · rw [sq_sqrt (by positivity)]; linarith

end
end Journal.BB

namespace Journal.BB
open MeasureTheory Real Finset
noncomputable section

/-- eq:BB_numerical_regret_bound, uniformly over means and arm counts
for priors bounded by p. -/
theorem numerical_regret.{u,v} (N : ℕ) (p ε : ℝ) (hp : 0 ≤ p) (he : 0 < ε) :
    ∃ (G : ℕ) (c C : ℝ), Admissible (N-1) G c ∧ 0 < C ∧
    ∀ {ι : Type u} {Ω : Type v} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
      {P : Measure Ω} [IsProbabilityMeasure P] (E : Model ι Ω P) (_cap : ∀ i, E.mass i ≤ p)
      (star : ι) (_hbest : ∀ i, E.μ i ≤ E.μ star)
      (act : ℕ → Ω → ι) (q : ℕ → Ω → Plan ι (N-1)),
      Follows (P:=P) (indices E G c act) act q → ∀ n : ℕ,
      regret P (fun i => E.μ star-E.μ i) act G n ≤
      C*(∑ i : ι, (E.μ star-E.μ i))+
      (1/2+ε)*log ((Fintype.card ι*G+n:ℕ)+1:ℝ)*(∑ i : ι, 1/(E.μ star-E.μ i)) := by
  obtain ⟨G,c,warm,strict,small⟩ := finite_tuning (N-1) he
  have gpos : 0 < G := by
    have : 0 < (G:ℝ) := by linarith [Nat.cast_nonneg (α:=ℝ) (N-1)]
    exact_mod_cast this
  have ad : Admissible (N-1) G c := ⟨gpos,warm,strict.le⟩
  obtain ⟨C,_,C0,H⟩ := uniform_counts.{u,v} hp ad strict small
  refine ⟨G,c,C,ad,C0,?_⟩
  intro ι Ω _ _ _ P _ E cap star hbest act q policy n
  exact sum_regret _ star hbest G n act _ _ _ (fun i hi => H E cap star act q policy i hi n)

end
end Journal.BB
