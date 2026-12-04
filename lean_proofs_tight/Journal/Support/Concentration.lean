import Mathlib

namespace Journal
open MeasureTheory ProbabilityTheory Real Finset
noncomputable section
variable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι]
variable {P : Measure Ω} [IsProbabilityMeasure P]

def average (X : ℕ → Ω → ℝ) (m : ℕ) (ω : Ω) : ℝ :=
  (∑ j ∈ range m, X j ω) / m

def good (X : ι → ℕ → Ω → ℝ) (μ : ι → ℝ) (radius : ℕ → ℝ) (k : ℕ) : Set Ω :=
  {ω | ∀ i m, m ∈ Icc 1 k → |average (X i) m ω - μ i| ≤ radius m}

/-- A deterministic prefix tail, followed by the finite union over arms and
prefix lengths. Equality at the radius belongs to the good event. -/
theorem prefix_union (X : ι → ℕ → Ω → ℝ) (μ : ι → ℝ) (v : NNReal) (hv : 0 < v)
    (b : ℝ) (hb : 0 ≤ b) (k : ℕ)
    (hind : ∀ i, iIndepFun (fun j ω => X i j ω - μ i) P)
    (hmgf : ∀ i j, HasSubgaussianMGF (fun ω => X i j ω - μ i) v P) :
    P.real (good X μ (fun m => sqrt (2*v*b*log (k+1)/m)) k)ᶜ ≤
      2 * Fintype.card ι * k * (k+1 : ℝ)^(-b) := by
  classical
  let bad (i : ι) (m : ℕ) := {ω | sqrt (2*v*b*log (k+1)/m) < |average (X i) m ω - μ i|}
  have hsub : (good X μ (fun m => sqrt (2*v*b*log (k+1)/m)) k)ᶜ ⊆
      ⋃ i, ⋃ m ∈ Icc 1 k, bad i m := by
    intro ω hω
    simp only [Set.mem_compl_iff, good, Set.mem_setOf_eq, not_forall, not_le, exists_prop] at hω
    obtain ⟨i,m,hm,hf⟩ := hω
    exact Set.mem_iUnion.mpr ⟨i, Set.mem_iUnion.mpr ⟨m, Set.mem_iUnion.mpr ⟨hm,hf⟩⟩⟩
  have bound (i : ι) (m : ℕ) (hm : m ∈ Icc 1 k) :
      P.real (bad i m) ≤ 2*(k+1 : ℝ)^(-b) := by
    have hm' : (0 : ℝ) < m := by exact_mod_cast (Finset.mem_Icc.mp hm).1
    have hv' : (0 : ℝ) < v := hv
    let r := sqrt (2*v*b*log (k+1)/m)
    let S (ω : Ω) := ∑ j ∈ range m, (X i j ω - μ i)
    have H := HasSubgaussianMGF.sum_of_iIndepFun (hind i) (s := range m)
      (c := fun _ => v) (fun j _ => hmgf i j)
    have H' : HasSubgaussianMGF S (m • v) P := by simpa [S] using H
    have hr : 0 ≤ (m : ℝ)*r := mul_nonneg hm'.le (sqrt_nonneg _)
    have hu := measureReal_union_le (μ := P) {ω | (m : ℝ)*r ≤ S ω} {ω | (m : ℝ)*r ≤ -S ω}
    have hs : bad i m ⊆ {ω | (m : ℝ)*r ≤ S ω} ∪ {ω | (m : ℝ)*r ≤ -S ω} := by
      intro ω hω
      have he : average (X i) m ω - μ i = S ω / m := by
        simp [S, average, sum_sub_distrib]; field_simp
      change r < |average (X i) m ω - μ i| at hω
      rw [he, abs_div, abs_of_pos hm', lt_div_iff₀ hm'] at hω
      simpa [le_abs, or_comm, mul_comm] using hω.le
    have he : exp (-((m : ℝ)*r)^2/(2*((m : ℝ)*(v : ℝ)))) = (k+1 : ℝ)^(-b) := by
      have hl : 0 ≤ log (k+1 : ℝ) := log_nonneg (by norm_num)
      rw [rpow_def_of_pos (by positivity)]
      congr 1
      simp only [mul_pow, r, sq_sqrt (by positivity : 0 ≤ 2*(v : ℝ)*b*log (k+1)/m)]
      field_simp
    have hp := H'.measure_ge_le hr
    have hn := H'.neg.measure_ge_le hr
    simp only [Pi.neg_apply, nsmul_eq_mul, NNReal.coe_mul, NNReal.coe_natCast] at hp hn
    rw [he] at hp hn
    linarith [measureReal_mono (μ := P) hs]
  calc
    _ ≤ _ := measureReal_mono hsub
    _ ≤ ∑ i, P.real (⋃ m ∈ Icc 1 k, bad i m) := measureReal_iUnion_fintype_le _
    _ ≤ ∑ i, ∑ m ∈ Icc 1 k, P.real (bad i m) :=
      sum_le_sum fun i _ => measureReal_biUnion_finset_le _ _
    _ ≤ ∑ _i : ι, ∑ _m ∈ Icc 1 k, 2*(k+1 : ℝ)^(-b) :=
      sum_le_sum fun i _ => sum_le_sum fun m hm => bound i m hm
    _ = _ := by simp; ring

/-- The prior contributes a deterministic bias bounded by B/m. -/
theorem posterior_confidence (p m prior emp μ B s G l : ℝ) (hp : 0 ≤ p)
    (hG : 0 < G) (hm : G ≤ m) (hl : log 2 ≤ l)
    (hB : p * |prior-μ| ≤ B) (hs : 0 ≤ s)
    (he : |emp-μ| ≤ s * sqrt (l/m)) :
    |(p*prior + m*emp)/(p+m) - μ| ≤ (s + B/sqrt (G*log 2))*sqrt (l/m) := by
  have h2 : 0 < log 2 := log_pos (by norm_num)
  have hm' : 0 < m := by linarith
  have ht : 0 < p+m := by positivity
  have hB' : 0 ≤ B := (mul_nonneg hp (abs_nonneg _)).trans hB
  have hx : (p*prior+m*emp)/(p+m)-μ = (p*(prior-μ)+m*(emp-μ))/(p+m) := by
    field_simp; ring
  have hr : sqrt (G*log 2) ≤ m * sqrt (l/m) := by
    have H : G*log 2 ≤ m*l := mul_le_mul hm hl h2.le hm'.le
    nth_rw 1 [← sqrt_sq hm'.le]
    rw [← sqrt_mul (sq_nonneg m)]
    apply sqrt_le_sqrt
    convert H using 1
    field_simp
  have hb : B/m ≤ B/sqrt (G*log 2)*sqrt (l/m) := by
    rw [div_le_iff₀ hm', div_mul_eq_mul_div, div_mul_eq_mul_div, le_div_iff₀ (sqrt_pos.2 (by positivity))]
    nlinarith [mul_le_mul_of_nonneg_left hr hB']
  rw [hx, abs_div, abs_of_pos ht, add_mul]
  calc
    _ ≤ (|p*(prior-μ)| + |m*(emp-μ)|)/(p+m) := by gcongr; exact abs_add_le ..
    _ ≤ (B + m*(s*sqrt (l/m)))/m := by
      rw [abs_mul, abs_mul, abs_of_nonneg hp, abs_of_pos hm']
      gcongr; linarith
    _ = s*sqrt (l/m)+B/m := by field_simp; ring
    _ ≤ _ := by linarith
end
end Journal
