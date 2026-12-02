import Mathlib

namespace Journal.NIG
open Real MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal
noncomputable section

/-- Gaussian exponential moment used in lem:env. -/
private theorem quarter_moment :
    Integrable (fun x : ℝ => exp (x^2/4)) (gaussianReal 0 1) ∧
    ∫ x : ℝ, exp (x^2/4) ∂gaussianReal 0 1 = sqrt 2 := by
  let d := (sqrt (2*π))⁻¹
  have density (x : ℝ) : gaussianPDFReal 0 1 x * exp (x^2/4) = d*exp (-(1/4:ℝ)*x^2) := by
    simp only [gaussianPDFReal,NNReal.coe_one,mul_one,sub_zero,d]
    rw [mul_assoc, ← exp_add]
    congr 2; ring
  constructor
  · rw [gaussianReal_of_var_ne_zero 0 (by norm_num : (1:NNReal) ≠ 0)]
    apply (integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
      (ae_of_all _ fun _ => gaussianPDF_lt_top)).mpr
    simpa only [smul_eq_mul,toReal_gaussianPDF,density] using
      (show Integrable (fun x : ℝ => d*exp (-(1/4:ℝ)*x^2)) from
        (integrable_exp_neg_mul_sq (by norm_num : (0:ℝ)<1/4)).const_mul d)
  · rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1:NNReal) ≠ 0)]
    simp only [smul_eq_mul,density]
    rw [integral_const_mul,integral_gaussian]
    dsimp [d]
    rw [inv_mul_eq_div]
    rw [← sqrt_div (by positivity)]
    congr 1; field_simp; ring

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

def prefixSquare (Z : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  (∑ j ∈ range (n+1), (Z j ω)^2)/(n+1:ℝ)

/-- The exponential Markov argument summed over all positive prefix lengths.
The normalized exponential terms have expectations 2^(-m), which sum to one. -/
theorem prefix_envelope (Z : ℕ → Ω → ℝ) (hm : ∀ j, Measurable (Z j))
    (hind : iIndepFun Z P) (hlaw : ∀ j, P.map (Z j) = gaussianReal 0 1) :
    ∃ V : Ω → ℝ, Measurable V ∧ (∀ ω, 0 ≤ V ω) ∧ Integrable (fun ω => V ω^2) P ∧
      (∀ᵐ ω ∂P, ∀ n, prefixSquare Z n ω ≤ V ω) ∧
      ∀ u, 6*log 2 ≤ u → P.real {ω | ∃ n, u < prefixSquare Z n ω} ≤ 2*sqrt 2*exp (-u/4) := by
  let u₀ := 6*log 2
  let Y := fun j ω => (Z j ω)^2
  let mass := fun (n : ℕ) (ω : Ω) => exp (((∑ j ∈ range (n+1), Y j ω) - (n+1:ℝ)*u₀)/4)
  have ym (j) : Measurable (Y j) := (hm j).pow_const 2
  have yi : iIndepFun Y P := hind.comp (fun _ x => x^2) (fun _ => measurable_id.pow_const 2)
  have single (j) : Integrable (fun ω => exp ((1/4:ℝ)*Y j ω)) P ∧ mgf (Y j) P (1/4) = sqrt 2 := by
    have I : Integrable (fun x : ℝ => exp (x^2/4)) (P.map (Z j)) := by rw [hlaw]; exact quarter_moment.1
    have E := integral_map (hm j).aemeasurable I.1
    rw [hlaw,quarter_moment.2] at E
    simpa [mgf,Y,div_eq_mul_inv,mul_comm] using And.intro (I.comp_measurable (hm j)) E.symm
  have mass_eq (n : ℕ) (ω : Ω) : mass n ω =
      exp ((n+1:ℝ)*(-u₀/4))*exp ((1/4:ℝ)*(∑ j ∈ range (n+1), Y j ω)) := by
    rw [← exp_add]; unfold mass; congr 1; ring
  have integ (n : ℕ) : Integrable (mass n) P := by
    simp_rw [funext (mass_eq n)]
    apply Integrable.const_mul
    simpa only [sum_apply] using yi.integrable_exp_mul_sum ym (s:=range (n+1)) (fun j _ => (single j).1)
  have intMass (n : ℕ) : ∫ ω, mass n ω ∂P = (1/2:ℝ)^(n+1) := by
    rw [funext (mass_eq n), integral_const_mul]
    change _ * mgf (fun ω => ∑ j ∈ range (n+1), Y j ω) P (1/4) = _
    rw [show (fun ω => ∑ j ∈ range (n+1), Y j ω) = ∑ j ∈ range (n+1), Y j by funext ω; simp, yi.mgf_sum (t:=(1/4:ℝ)) ym (range (n+1))]
    simp_rw [(fun j => (single j).2)]
    simp only [prod_const,card_range]
    rw [← Nat.cast_one (R:=ℝ), ← Nat.cast_add, exp_nat_mul, ← mul_pow]
    congr 1
    rw [show sqrt 2 = exp (log 2/2) by rw [exp_half,exp_log (by norm_num)],←exp_add]
    rw [show -u₀/4+log 2/2 = -log 2 by dsimp [u₀]; ring,exp_neg,exp_log (by norm_num)]
    norm_num
  let S (ω : Ω) : ℝ≥0∞ := ∑' n, ENNReal.ofReal (mass n ω)
  have mmass (n : ℕ) : Measurable (mass n) := by unfold mass Y; fun_prop
  have mS : Measurable S := Measurable.ennreal_tsum (fun n => (mmass n).ennreal_ofReal)
  have hmass n ω : 0 ≤ mass n ω := (exp_pos _).le
  have total : ∫⁻ ω, S ω ∂P = 1 := by
    rw [show S = _ from rfl, lintegral_tsum (fun n => ((mmass n).ennreal_ofReal).aemeasurable)]
    simp_rw [← ofReal_integral_eq_lintegral_ofReal (integ _) (ae_of_all _ (hmass _)),intMass]
    have hs := (summable_nat_add_iff 1).mpr (summable_geometric_of_lt_one (by norm_num : (0:ℝ)≤1/2) (by norm_num))
    rw [← ENNReal.ofReal_tsum_of_nonneg (fun _ => by positivity) hs]
    simp_rw [pow_succ]
    rw [tsum_mul_right, tsum_geometric_of_lt_one (by norm_num) (by norm_num)]
    norm_num
  have finite : ∀ᵐ ω ∂P, S ω < ⊤ := ae_lt_top' mS.aemeasurable (by rw [total]; norm_num)
  have intS := integrable_toReal_of_lintegral_ne_top mS.aemeasurable (by rw [total]; norm_num)
  have dom : ∀ᵐ ω ∂P, ∀ n, mass n ω ≤ (S ω).toReal := by
    filter_upwards [finite] with ω hω
    intro n
    simpa [hmass] using ENNReal.toReal_mono hω.ne (ENNReal.le_tsum n (f:=fun n => ENNReal.ofReal (mass n ω)))
  have scale (n : ℕ) (ω : Ω) : mass n ω = exp ((n+1:ℝ)*(prefixSquare Z n ω-u₀)/4) := by
    unfold mass prefixSquare Y
    congr 1
    field_simp
  let V (ω : Ω) := max 0 (⨆ n, prefixSquare Z n ω)
  have mV : Measurable V := measurable_const.max (Measurable.iSup fun n => by unfold prefixSquare; fun_prop)
  have u0 : 0 ≤ u₀ := by dsimp [u₀]; positivity
  have sqbound : ∀ᵐ ω ∂P, ∀ n, (prefixSquare Z n ω)^2 ≤ 2*u₀^2 + 64*(S ω).toReal := by
    filter_upwards [dom] with ω H
    intro n
    let x := prefixSquare Z n ω
    have hx : 0 ≤ x := by unfold x prefixSquare; positivity
    by_cases small : x ≤ u₀
    · nlinarith [sq_le_sq₀ hx u0 |>.2 small, ENNReal.toReal_nonneg (a:=S ω),sq_nonneg u₀]
    · have hpos : 0 ≤ (x-u₀)/4 := by linarith
      have hh := Real.pow_div_factorial_le_exp _ hpos 2
      norm_num at hh
      have he : exp ((x-u₀)/4) ≤ mass n ω := by
        rw [scale]
        apply exp_le_exp.mpr
        nlinarith [mul_nonneg (Nat.cast_nonneg (α:=ℝ) n) (sub_nonneg.mpr (le_of_not_ge small))]
      change x^2 ≤ _
      nlinarith [H n,sq_nonneg (x-2*u₀)]
  have all : ∀ᵐ ω ∂P, (∀ n, prefixSquare Z n ω ≤ V ω) ∧ V ω^2 ≤ 2*u₀^2 + 64*(S ω).toReal := by
    filter_upwards [sqbound] with ω hb
    let B := 2*u₀^2+64*(S ω).toReal
    have b0 : 0 ≤ B := by dsimp [B]; positivity
    have upper n : prefixSquare Z n ω ≤ sqrt B := by nlinarith [hb n,sq_sqrt b0,sqrt_nonneg B]
    have bounded : BddAbove (Set.range (fun n => prefixSquare Z n ω)) := ⟨sqrt B,by rintro _ ⟨n,rfl⟩; exact upper n⟩
    have hV : V ω ≤ sqrt B := max_le (sqrt_nonneg _) (ciSup_le upper)
    refine ⟨fun n => (le_ciSup bounded n).trans (le_max_right _ _),?_⟩
    exact (pow_le_pow_left₀ (le_max_left _ _) hV 2).trans_eq (sq_sqrt b0)
  refine ⟨V,mV,fun _ => le_max_left _ _, ?_, all.mono (fun _ hh => hh.1), ?_⟩
  · apply ((integrable_const (2*u₀^2)).add (intS.const_mul 64)).mono' (mV.pow_const 2).aestronglyMeasurable
    filter_upwards [all] with ω H
    change ‖V ω ^ 2‖ ≤ _
    rw [Real.norm_eq_abs,abs_of_nonneg (sq_nonneg _)]
    exact H.2
  · intro u hu
    let c := exp ((u-u₀)/4)
    have hsub : {ω | ∃ n, u < prefixSquare Z n ω} ≤ᵐ[P] {ω | c ≤ (S ω).toReal} := by
      filter_upwards [dom] with ω H
      rintro ⟨n,hn⟩
      apply le_trans _ (H n)
      rw [scale]
      apply exp_le_exp.mpr
      nlinarith [mul_nonneg (Nat.cast_nonneg (α:=ℝ) n) (show 0 ≤ prefixSquare Z n ω-u₀ by linarith)]
    have prob := mul_meas_ge_le_integral_of_nonneg (μ:=P) (ae_of_all _ fun ω => (S ω).toReal_nonneg) intS c
    have expS : ∫ ω, (S ω).toReal ∂P = 1 := by rw [integral_toReal mS.aemeasurable finite,total]; norm_num
    have massLe := ENNReal.toReal_mono (measure_ne_top P _) (measure_mono_ae hsub)
    have hc : 0 < c := exp_pos _
    apply le_trans massLe
    apply le_of_mul_le_mul_left _ hc
    rw [expS] at prob
    apply prob.trans_eq
    dsimp [c,u₀]
    rw [show (u-6*log 2)/4 = u/4 - (log 2 + log 2/2) by ring, exp_sub, exp_add, exp_half,
      exp_log (by norm_num), show -u/4 = -(u/4) by ring, exp_neg]
    field_simp
end
end Journal.NIG
