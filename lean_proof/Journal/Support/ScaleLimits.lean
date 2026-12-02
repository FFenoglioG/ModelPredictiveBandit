import Journal.Support.Tuning

namespace Journal.NIG
open Real MeasureTheory Topology Filter
noncomputable section
variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- Dominated convergence for the floor limit in cor:nig_num_c. Integer
floors tending to infinity suffice to exhibit admissible finite parameters. -/
theorem floor_limit (U : Ω → ℝ) (hU : Measurable U) (h0 : ∀ ω, 0 ≤ U ω)
    (h2 : MemLp U 2 P) (A b : ℝ) (ha : 0 ≤ A) (hb : 0 ≤ b) :
    Tendsto (fun n : ℕ => ∫ ω, (A+b*max 1 (U ω/(n+1:ℝ)))^2 ∂P) atTop (𝓝 ((A+b)^2)) := by
  let bound := fun ω => (A+b+b*U ω)^2
  have intBound : Integrable bound P := ((memLp_const (μ:=P) (p:=2) (A+b)).add (h2.const_mul b)).integrable_sq
  have lim : Tendsto (fun n : ℕ => ∫ ω, (A+b*max 1 (U ω/(n+1:ℝ)))^2 ∂P) atTop
      (𝓝 (∫ _ : Ω, (A+b)^2 ∂P)) := by
    refine tendsto_integral_of_dominated_convergence bound ?_ intBound ?_ ?_
    · intro n; fun_prop
    · intro n
      apply ae_of_all
      intro ω
      rw [Real.norm_eq_abs,abs_of_nonneg (sq_nonneg _)]
      have hN : (1:ℝ) ≤ n+1 := by linarith [Nat.cast_nonneg (α:=ℝ) n]
      have hR : max 1 (U ω/(n+1:ℝ)) ≤ 1+U ω :=
        max_le (by linarith [h0 ω]) (by linarith [div_le_self (h0 ω) hN])
      apply pow_le_pow_left₀ (add_nonneg ha (mul_nonneg hb (le_trans zero_le_one (le_max_left _ _))))
      dsimp [bound]
      linarith [mul_le_mul_of_nonneg_left hR hb]
    · apply ae_of_all
      intro ω
      apply tendsto_const_nhds.congr'
      filter_upwards [eventually_ge_atTop (⌈U ω⌉₊)] with n hn
      have hh := (Nat.le_ceil (U ω)).trans (Nat.cast_le.mpr hn)
      rw [max_eq_left ((div_le_one (by positivity)).mpr (by linarith)),mul_one]
  simpa using lim

/-- After taking the floor limit, the remaining coefficient tends to
8 a σ² as the integer warm-up tends to infinity. -/
theorem warmup_limit (σ B p h a : ℝ) (ha : 0 ≤ a) :
    Tendsto (fun G : ℕ => (A σ B h a G +
      A σ B h a G * sqrt (C p G)/(1-eta h G)*(1+eta h G))^2) atTop (𝓝 (8*a*σ^2)) := by
  have grow : Tendsto (fun G : ℕ => sqrt ((G:ℝ)*log 2)) atTop atTop :=
    tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.atTop_mul_const (log_pos (by norm_num)))
  have err : Tendsto (fun G : ℕ => B/sqrt ((G:ℝ)*log 2)) atTop (𝓝 0) := by
    simpa [div_eq_mul_inv] using (tendsto_inv_atTop_zero.comp grow).const_mul B
  have d : Tendsto (fun G : ℕ => D σ B a G) atTop (𝓝 (sqrt (2*a)*σ)) := by
    simpa [D] using err.const_add (sqrt (2*a)*σ)
  have limA : Tendsto (fun G : ℕ => A σ B h a G) atTop (𝓝 (sqrt (2*a)*σ)) := by
    simpa [A] using d.mul ((tendsto_const_div_atTop_nhds_zero_nat (2*h)).const_add 1)
  have cap : Tendsto (fun G : ℕ => C p G) atTop (𝓝 1) := by
    simpa [C] using (tendsto_const_div_atTop_nhds_zero_nat p).const_add 1
  have e : Tendsto (fun G : ℕ => eta h G) atTop (𝓝 0) := by
    simpa [eta,div_div] using tendsto_const_div_atTop_nhds_zero_nat (h/2)
  have H := (limA.add (((limA.mul cap.sqrt).div (e.const_sub 1) (by norm_num)).mul (e.const_add 1))).pow 2
  convert H using 2
  simp only [sqrt_one,mul_one,sub_zero,add_zero,div_one]
  nlinarith [sq_sqrt (by linarith : 0 ≤ 2*a),show (sqrt (2*a)*σ+sqrt (2*a)*σ)^2 = 4*(sqrt (2*a))^2*σ^2 by ring]
end
end Journal.NIG
