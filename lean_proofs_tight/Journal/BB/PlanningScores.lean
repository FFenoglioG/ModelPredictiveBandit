import Journal.BB.Model

namespace Journal.BB
open Real Finset Filter Topology
noncomputable section

/-- Ratio of the lower exploration term to the empirical-radius bonus. -/
def ratio (h p m : ℝ) := (1-h/(2*(p+m+1))) * sqrt (m/(p+m+1))

theorem ratio_pos {h p m : ℝ} (hp : 0 ≤ p) (hm : 0 < m) (hg : h/2 < m) :
    0 < ratio h p m := by
  unfold ratio
  apply mul_pos _ (sqrt_pos.2 (by positivity))
  apply sub_pos.mpr
  rw [div_lt_one (by positivity)]
  linarith

/-- Use separate worst-case masses for the two factors. -/
def ratioFloor (h b m : ℝ) := (1-h/(2*(m+1)))*sqrt (m/(b+m+1))

theorem ratio_floor_le {h m : ℝ} (hh : 0 ≤ h) (hm : 0 < m) (hg : h/2 < m)
    {p b : ℝ} (hp : 0 ≤ p) (hb : p ≤ b) : ratioFloor h b m ≤ ratio h p m := by
  unfold ratioFloor ratio
  apply mul_le_mul _ _ (sqrt_nonneg _) _
  · apply sub_le_sub_left
    exact div_le_div_of_nonneg_left hh (by positivity) (by linarith)
  · apply sqrt_le_sqrt
    exact div_le_div_of_nonneg_left hm.le (by positivity) (by linarith)
  · apply sub_nonneg.mpr
    rw [div_le_one (by positivity)]; linarith

theorem ratio_floor_pos {h b m : ℝ} (hb : 0 ≤ b) (hm : 0 < m) (hg : h/2 < m) :
    0 < ratioFloor h b m := by
  apply mul_pos _ (sqrt_pos.2 (by positivity))
  apply sub_pos.mpr
  rw [div_lt_one (by positivity)]; linarith

theorem ratio_le_one {h p m : ℝ} (hh : 0 ≤ h) (hp : 0 ≤ p) (hm : 0 < m) :
    ratio h p m ≤ 1 := by
  unfold ratio
  apply (mul_le_mul_of_nonneg_right (show 1-h/(2*(p+m+1)) ≤ 1 by
    linarith [div_nonneg hh (by positivity : 0 ≤ 2*(p+m+1))]) (sqrt_nonneg _)).trans
  rw [one_mul, Real.sqrt_le_one]
  exact (div_le_one (by positivity)).mpr (by linarith)

theorem ratio_floor_limit (h p : ℝ) : Tendsto (fun m : ℕ => ratioFloor h p m) atTop (𝓝 1) := by
  have den : Tendsto (fun m : ℕ => p+(m:ℝ)+1) atTop atTop :=
    tendsto_atTop_add_const_right _ 1 (tendsto_atTop_add_const_left _ p tendsto_natCast_atTop_atTop)
  have small (b : ℝ) : Tendsto (fun m : ℕ => b/(p+(m:ℝ)+1)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop den
  have quot : Tendsto (fun m : ℕ => (m:ℝ)/(p+m+1)) atTop (𝓝 1) := by
    have H := (small (p+1)).const_sub 1
    simp only [sub_zero] at H
    apply H.congr'
    filter_upwards [den.eventually_gt_atTop 0] with m hm
    field_simp
    ring
  have small' : Tendsto (fun m : ℕ => (h/2)/((m:ℝ)+1)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right _ 1 tendsto_natCast_atTop_atTop)
  have H := (small'.const_sub 1).mul quot.sqrt
  simpa [ratioFloor, div_div, mul_comm] using H

/-- Uniform in every prior mass in [0,b]. -/
theorem ratio_uniform (h b : ℝ) (hh : 0 ≤ h) (ε : ℝ) (he : 0 < ε) :
    ∀ᶠ m : ℕ in atTop, ∀ p : ℝ, 0 ≤ p → p ≤ b → |ratio h p m - 1| < ε := by
  filter_upwards [(ratio_floor_limit h b).eventually (lt_mem_nhds (by linarith : 1-ε < 1)),
    (tendsto_natCast_atTop_atTop (R:=ℝ)).eventually_gt_atTop (h/2)] with m close mh
  intro p hp pb
  have hm : (0:ℝ) < m := by linarith
  have lo := ratio_floor_le hh hm mh hp pb
  have hi := ratio_le_one hh hp hm
  exact abs_lt.mpr ⟨by linarith, by linarith⟩

/-- The asymmetric bounds in lem:BB_scores for a posterior computed from
the empirical mean and a prior of mass p. -/
theorem planning_scores {ι : Type*} [Fintype ι] {h : ℕ} (q : Plan ι h)
    (n p prior r : ι → ℝ) (pmax c l : ℝ)
    (hn : ∀ i, 0 < n i) (hp : ∀ i, 0 ≤ p i) (hcap : ∀ i, p i ≤ pmax)
    (hprior : ∀ i, prior i ∈ Set.Icc (0:ℝ) 1) (hr : ∀ i, r i ∈ Set.Icc (0:ℝ) 1)
    (hc : 0 ≤ c) (hl : 0 ≤ l) (i : ι) :
    let s (j : ι) : IndexState := ⟨p j+n j, posterior (p j) (prior j) (n j) (r j), r j, 1⟩
    let W := marginal (fun j => index (s j) (c*sqrt l)) q i
    r i - (pmax+h)/n i + c*(1-h/(2*(p i+n i+1)))*sqrt (l/(p i+n i+1)) ≤ W ∧
    W ≤ r i + (pmax+h)/n i + c*sqrt (l/n i) := by
  intro s W
  let k := p i+n i
  let amp := c*sqrt l
  let B := amp/sqrt (k+1)
  have hk : 0 < k := add_pos_of_nonneg_of_pos (hp i) (hn i)
  have hnk : n i ≤ k := by dsimp [k]; linarith [hp i]
  have hB : 0 ≤ B := by dsimp [B,amp]; positivity
  have bias : |(s i).mean - r i| ≤ p i/k := by
    have he : (s i).mean-r i = p i*(prior i-r i)/k := by
      change (p i*prior i+n i*r i)/(p i+n i)-r i = _
      have hk' : p i+n i ≠ 0 := hk.ne'
      dsimp [k]; field_simp [hk']; ring
    rw [he,abs_div,abs_mul,abs_of_nonneg (hp i),abs_of_pos hk]
    have diff : |prior i-r i| ≤ 1 := abs_le.mpr
      ⟨by linarith [(hprior i).1,(hr i).2],by linarith [(hr i).1,(hprior i).2]⟩
    simpa using div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left diff (hp i)) hk.le
  have one : |(s i).empirical-(s i).mean| ≤ 1 := by
    rw [abs_sub_comm]
    exact bias.trans ((div_le_one hk).mpr (by dsimp [k]; linarith [hn i]))
  have err := marginal_error q s amp (fun j => add_pos_of_nonneg_of_pos (hp j) (hn j))
    (fun _ => zero_le_one) (mul_nonneg hc (sqrt_nonneg l)) i
  change |W-((s i).mean+B)| ≤ h*(|(s i).empirical-(s i).mean|/k + B/(2*(k+1))) at err
  have inv : |(s i).empirical-(s i).mean|/k ≤ 1/n i :=
    div_le_div₀ zero_le_one one (hn i) hnk
  have pb : p i/k ≤ pmax/n i := div_le_div₀ ((hp i).trans (hcap i)) (hcap i) (hn i) hnk
  have upper : W ≤ (s i).mean+B+h*(1/n i) := by
    unfold W marginal
    dsimp only
    rw [index_zero (s i) _ hk]
    apply add_le_add_right
    calc
      _ ≤ ∑ _ : Fin h, 1/n i := by
        apply sum_le_sum
        intro t _
        let z := q.first.val i + past q t i
        have hz : 0 ≤ z := (allocation_mem q t i).1
        have dz := (index_derivative (s i) amp z hk zero_le_one hz).deriv
        have d : deriv (index (s i) amp) z ≤ 1/n i := by
          rw [dz]
          change k*((s i).empirical-(s i).mean)/(k+z)^2 -
            (amp/sqrt (k+1+z))/(2*(k+1+z)) ≤ _
          have num := (le_abs_self ((s i).empirical-(s i).mean)).trans one
          have den : k^2 ≤ (k+z)^2 := by gcongr; linarith
          have frac := div_le_div₀ hk.le (show k*((s i).empirical-(s i).mean) ≤ k by
            nlinarith [mul_le_mul_of_nonneg_left num hk.le]) (sq_pos_of_pos hk) den
          have ident : k/k^2 = 1/k := by field_simp
          rw [ident] at frac
          have last : 1/k ≤ 1/n i := one_div_le_one_div_of_le (hn i) hnk
          have amp0 : 0 ≤ amp := mul_nonneg hc (sqrt_nonneg l)
          linarith [show 0 ≤ (amp/sqrt (k+1+z))/(2*(k+1+z)) by positivity]
        exact (mul_le_mul_of_nonneg_left d ((q.tail t).property.1 i)).trans
          (by simpa using mul_le_mul_of_nonneg_right (weight_le_one (q.tail t) i) (one_div_nonneg.mpr (hn i).le))
      _ = _ := by simp
  have hbonus : B ≤ c*sqrt (l/n i) := by
    rw [sqrt_div hl, ← mul_div_assoc]
    exact div_le_div_of_nonneg_left (mul_nonneg hc (sqrt_nonneg _)) (sqrt_pos.2 (hn i))
      (sqrt_le_sqrt (by linarith : n i ≤ k+1))
  have correct : c*(1-(h:ℝ)/(2*(k+1)))*sqrt (l/(k+1)) = B-h*(B/(2*(k+1))) := by
    rw [sqrt_div hl]; dsimp [B,amp]; ring
  change _ ≤ W ∧ W ≤ _
  rw [correct]
  constructor
  · linarith [(abs_le.mp err).1,(abs_le.mp bias).1,mul_le_mul_of_nonneg_left inv (Nat.cast_nonneg (α:=ℝ) h),
      show (pmax+(h:ℝ))/n i = pmax/n i+h*(1/n i) by ring]
  · linarith [(abs_le.mp bias).2,show (pmax+(h:ℝ))/n i = pmax/n i+h*(1/n i) by ring]

end
end Journal.BB
