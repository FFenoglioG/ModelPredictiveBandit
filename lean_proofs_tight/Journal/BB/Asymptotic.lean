import Journal.BB.LastPull
import Journal.BB.Regret

namespace Journal.BB
open Real MeasureTheory Filter Topology Finset
noncomputable section
open Classical

private theorem heavy_correction (D p h c : ℝ) :
    Tendsto (fun T : ℕ => (p+h)/((T:ℝ)/D)+c*sqrt (log (T+1:ℝ)/((T:ℝ)/D))) atTop (𝓝 0) := by
  have H := isLittleO_log_id_atTop.tendsto_div_nhds_zero.comp (tendsto_natCast_atTop_atTop (R:=ℝ))
  have sub := tendsto_log_nat_add_one_sub_log.div_atTop (tendsto_natCast_atTop_atTop (R:=ℝ))
  have quot : Tendsto (fun n : ℕ => log (n+1:ℝ)/n) atTop (𝓝 0) := by
    convert sub.add H using 1
    · ext n; simp; ring
    · norm_num
  have A := tendsto_const_div_atTop_nhds_zero_nat ((p+h)*D)
  have both := A.add ((quot.mul_const D).sqrt.const_mul c)
  convert both using 1
  · ext n
    change (p+h)/((n:ℝ)/D)+c*sqrt (log (n+1:ℝ)/((n:ℝ)/D)) =
      (p+h)*D/n+c*sqrt (log (n+1:ℝ)/n*D)
    simp only [div_div_eq_mul_div,div_mul_eq_mul_div]
  · simp

variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

/-- At the last pull of a frequently played arm, the selected score is near
its empirical mean. Every competing arm must already have accumulated a
logarithmic number of observations. -/
theorem eventual_count_lower (E : Model ι Ω P) (star i : ι) (hbest : ∀ j, E.μ j ≤ E.μ star)
    {G h : ℕ} {c : ℝ} (ad : Admissible h G c) (gap : 0 < E.μ star-E.μ i)
    (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h)
    (policy : Follows (P:=P) (indices E G c act) act plans) {y : ℝ}
    (hy : y < c^2/(E.μ star-E.μ i)^2) :
    ∀ᵐ ω ∂P, ∀ᶠ T : ℕ in atTop,
      y ≤ (count G act (T-Fintype.card ι*G) ω i:ℝ)/log T := by
  let Δ := E.μ star-E.μ i
  let M : ℝ := Fintype.card ι
  let D := 2*M
  let p := largest E.mass
  have hp : 0 ≤ p := (add_pos (E.αpos i) (E.βpos i)).le.trans (le_largest E.mass i)
  have cp := critical_pos.trans_le ad.2.2
  have mp : 0 < M := by dsimp [M]; exact_mod_cast Fintype.card_pos (α:=ι)
  have dp : 0 < D := by dsimp [D]; positivity
  have cont : ContinuousAt (fun e : ℝ => (c-e)^2/(Δ+3*e)^2) 0 :=
    (by fun_prop : ContinuousAt (fun e : ℝ => (c-e)^2) 0).div (by fun_prop) (by simpa using gap.ne')
  have near := cont.eventually (lt_mem_nhds (show y < (c-0)^2/(Δ+3*0)^2 by simpa [Δ] using hy))
  have small := ((near.and (gt_mem_nhds cp)).and (gt_mem_nhds (by norm_num : (0:ℝ)<1))).filter_mono
    (nhdsWithin_le_nhds (s:=Set.Ioi 0))
  obtain ⟨ε,⟨⟨coef,ec⟩,e1⟩,ep⟩ := (small.and (self_mem_nhdsWithin (a:=0) (s:=Set.Ioi 0))).exists
  change 0 < ε at ep
  have ce := sub_pos.mpr ec
  have denom : 0 < Δ+3*ε := by dsimp [Δ]; linarith
  let A := (c-ε)^2/(Δ+3*ε)^2
  have loglim := ((log_ratios D dp).1.const_mul A)
  simp only [mul_one] at loglim
  have largeT := loglim.eventually (lt_mem_nhds coef)
  obtain ⟨m₁,lower⟩ := correction_large p hp h c (c-ε) cp.le (by linarith)
  have scorePath := score_bounds E ad.1 cp.le (le_largest E.mass) act plans
  have acc := ae_all_iff.mpr (fun j => eventually_accurate E j ep)
  have unit := ae_all_iff.mpr (fun j => ae_all_iff.mpr (E.reward_unit j))
  filter_upwards [scorePath,selected_score E act plans policy,acc,unit] with ω scores sel accuracy U
  obtain ⟨m₂,accurate⟩ := eventually_atTop.mp (eventually_all.mpr accuracy)
  let m₀ := max m₁ m₂
  obtain ⟨k₀,force⟩ := eventually_atTop.mp (small_counts p hp ad m₀ 3)
  have linear : Tendsto (fun T : ℕ => (T:ℝ)/D) atTop atTop := tendsto_natCast_atTop_atTop.atTop_div_const dp
  filter_upwards [eventually_gt_atTop (2*(Fintype.card ι*G)+1),linear.eventually_ge_atTop (max (m₀:ℝ) k₀),
    (heavy_correction D p h c).eventually (gt_mem_nhds ep),largeT] with T ht lin upperT lc
  let n := T-Fintype.card ι*G
  have hn : 0 < n := by dsimp [n]; omega
  obtain ⟨t,tn,heavy⟩ := heavy_pull (fun t => act t ω) n hn
  let j := act t ω
  let num (a : ι) := count G act t ω a
  let k := @clock ι _ G t
  let l := log (k+1:ℝ)
  let r (a : ι) := average (E.reward a) (num a) ω
  have valid (a) : G ≤ num a ∧ num a ≤ k := count_valid G act t ω a
  have positive (a) : 0 < (num a:ℝ) := by exact_mod_cast ad.1.trans_le (valid a).1
  have tp : 1 < (T:ℝ) := by exact_mod_cast (by omega : 1 < T)
  have hcut : (T:ℝ)/D ≤ num j := by
    have H : T ≤ 2*(Fintype.card ι * num j) := by
      have sub : rounds (fun s => act s ω=j) t+1 ≤ num j := by dsimp [num,count]; have := ad.1; omega
      have hh := Nat.mul_le_mul_left (Fintype.card ι) sub
      change n ≤ Fintype.card ι*(rounds (fun s => act s ω=j) t+1) at heavy
      have hh' := heavy.trans hh
      dsimp [n] at hh'; omega
    rw [div_le_iff₀ dp]
    dsimp [D,M]
    convert Nat.cast_le (α:=ℝ).mpr H using 1
    push_cast
    ring
  have mlarge : m₀ ≤ num j := by exact_mod_cast (le_max_left (m₀:ℝ) k₀).trans (lin.trans hcut)
  have kbig : k₀ ≤ k := by exact_mod_cast ((le_max_right (m₀:ℝ) k₀).trans (lin.trans hcut)).trans (Nat.cast_le.mpr (valid j).2)
  have kt : k ≤ T := by dsimp [k,clock]; dsimp [n] at tn; omega
  have lpos : log 2 ≤ l := log_le_log (by norm_num) (by
    have : 1 ≤ k := Nat.succ_pos _
    exact_mod_cast (by omega : 2 ≤ k+1))
  have hl := (log_pos (by norm_num : (1:ℝ)<2)).le.trans lpos
  have pre (a) := (scores t a).1
  have up := (scores t j).2
  change score E G c act plans t ω j ≤ r j+(p+h)/num j+c*sqrt (l/num j) at up
  have corr : (p+h)/num j+c*sqrt (l/num j) ≤ (p+h)/((T:ℝ)/D)+c*sqrt (log (T+1)/((T:ℝ)/D)) := by
    have tp' : 0 < (T:ℝ)/D := div_pos (by linarith) dp
    apply add_le_add (div_le_div_of_nonneg_left (by positivity) tp' hcut)
    apply mul_le_mul_of_nonneg_left _ cp.le
    apply sqrt_le_sqrt
    exact div_le_div₀ (log_nonneg (by linarith)) (log_le_log (by positivity) (by exact_mod_cast Nat.add_le_add_right kt 1)) tp' hcut
  have nearj : score E G c act plans t ω j ≤ r j+ε := by linarith
  have rr (a) := avg_unit (E.reward a) (num a) (ad.1.trans_le (valid a).1) ω (U a)
  have cap (a) : E.mass a ∈ Set.Icc (0:ℝ) p := ⟨(add_pos (E.αpos a) (E.βpos a)).le,le_largest _ _⟩
  have mi : m₀ ≤ num i := by
    by_contra! hsmall
    have f := force k kbig (num i) (mem_Ico.mpr ⟨(valid i).1,hsmall⟩) _ (cap i)
    have low := pre i
    change r i-(p+h)/num i+c*ratio h (E.mass i) (num i)*sqrt (l/num i) ≤ _ at low
    change 3 ≤ -(p+h)/num i+c*ratio h (E.mass i) (num i)*sqrt (l/num i) at f
    have order : score E G c act plans t ω i ≤ score E G c act plans t ω j := sel t i
    rw [neg_div] at f
    have ri : 0 ≤ r i := (rr i).1
    have rj : r j ≤ 1 := (rr j).2
    linarith
  have low := pre i
  change r i-(p+h)/num i+c*ratio h (E.mass i) (num i)*sqrt (l/num i) ≤ _ at low
  have L := lower (num i) ((le_max_left ..).trans mi) _ (cap i) l lpos
  rw [neg_div] at L
  have ai := abs_le.mp (accurate (num i) ((le_max_right ..).trans mi) i)
  have aj := abs_le.mp (accurate (num j) ((le_max_right ..).trans mlarge) j)
  change -ε ≤ r i-E.μ i ∧ _ at ai
  change _ ∧ r j-E.μ j ≤ ε at aj
  have order : score E G c act plans t ω i ≤ score E G c act plans t ω j := sel t i
  have radius : (c-ε)*sqrt (l/num i) ≤ Δ+3*ε := by dsimp [Δ]; linarith [hbest j, ai.1, aj.2]
  have sq := pow_le_pow_left₀ (mul_nonneg ce.le (sqrt_nonneg _)) radius 2
  rw [mul_pow,sq_sqrt (div_nonneg hl (positive i).le),←mul_div_assoc,div_le_iff₀ (positive i)] at sq
  have mono : num i ≤ count G act n ω i := Nat.add_le_add_left (rounds_mono_time _ tn.le) _
  have loglo : log ((T:ℝ)/D) ≤ l := log_le_log (div_pos (by linarith) dp)
    (by have := Nat.cast_le (α:=ℝ).mpr (valid j).2; linarith)
  apply lc.le.trans
  rw [←mul_div_assoc]
  apply div_le_div_of_nonneg_right _ (log_pos tp).le
  apply (mul_le_mul_of_nonneg_left loglo (div_nonneg (sq_nonneg _) (sq_nonneg _))).trans
  change ((c-ε)^2/(Δ+3*ε)^2)*l ≤ _
  rw [div_mul_eq_mul_div,div_le_iff₀ (sq_pos_of_pos denom)]
  nlinarith [mul_le_mul_of_nonneg_left (Nat.cast_le (α:=ℝ).mpr mono) (sq_nonneg (Δ+3*ε))]

end
end Journal.BB

namespace Journal.BB
open Real MeasureTheory Filter Topology Finset
noncomputable section
variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

/-- Expected pull counts have the same limiting coefficient as the
pathwise lower bound and the finite-time upper bounds. -/
theorem count_limit (E : Model ι Ω P) (star i : ι) (hbest : ∀ j, E.μ j ≤ E.μ star)
    {G h : ℕ} {c : ℝ} (ad : Admissible h G c) (gap : 0 < E.μ star-E.μ i)
    (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h)
    (policy : Follows (P:=P) (indices E G c act) act plans) :
    Tendsto (fun T : ℕ => (∫ ω, (count G act (T-Fintype.card ι*G) ω i:ℝ) ∂P)/log T) atTop
      (𝓝 (c^2/(E.μ star-E.μ i)^2)) := by
  let Δ := E.μ star-E.μ i
  let start := Fintype.card ι*G
  let X (T : ℕ) (ω : Ω) := (count G act (T-start) ω i:ℝ)/log T
  have int (T : ℕ) : Integrable (X T) P := by
    apply Integrable.div_const
    simpa [count] using (integrable_const (μ:=P) (G:ℝ)).add (rounds_integrable _ (policy.1 i) (T-start))
  have cp := critical_pos.trans_le ad.2.2
  have d2 : 0 < Δ^2 := sq_pos_of_pos gap
  have target : 0 < c^2/Δ^2 := div_pos (sq_pos_of_pos cp) d2
  apply tendsto_order.mpr
  constructor
  · intro b hb
    obtain ⟨y,by',yc⟩ := exists_between (max_lt hb target)
    have yp := (le_max_right b 0).trans_lt by'
    have below := (le_max_left b 0).trans_lt by'
    have lo := eventual_count_lower E star i hbest ad gap act plans policy yc
    have nonneg (T : ℕ) (ω : Ω) : 0 ≤ X T ω := by
      apply div_nonneg (Nat.cast_nonneg _)
      cases T with
      | zero => simp
      | succ T => apply log_nonneg; exact_mod_cast Nat.succ_pos T
    let Y (T : ℕ) (ω : Ω) := min y (X T ω)
    have lim : Tendsto (fun T => ∫ ω, Y T ω ∂P) atTop (𝓝 y) := by
      have H := tendsto_integral_of_dominated_convergence (μ:=P) (F:=Y) (f:=fun _ => y)
        (fun _ => y) (fun T => (aestronglyMeasurable_const.inf (int T).aestronglyMeasurable))
        (integrable_const _) (fun T => ae_of_all _ (fun ω => by
          rw [Real.norm_eq_abs,abs_of_nonneg (le_min yp.le (nonneg T ω))]
          exact min_le_left ..)) (by
            filter_upwards [lo] with ω hw
            apply tendsto_const_nhds.congr'
            exact hw.mono fun T hT => (min_eq_left hT).symm)
      simpa using H
    filter_upwards [lim.eventually (lt_mem_nhds below)] with T ht
    apply ht.trans_le
    rw [←integral_div]
    exact integral_mono ((integrable_const y).inf (int T)) (int T) (fun ω => min_le_right ..)
  · intro b hb
    have cond : c^2 < b*Δ^2 := (div_lt_iff₀ d2).mp hb
    obtain ⟨K,hK,kb⟩ := exists_between cond
    obtain ⟨C,_,_,bound⟩ := instance_counts E star ad hK
    have lg := tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop (R:=ℝ))
    have L := (tendsto_const_nhds (x:=C)).div_atTop lg
    have Kp : K/Δ^2 < b := (div_lt_iff₀ d2).mpr kb
    have lim := L.add (((log_ratios 1 zero_lt_one).2.const_mul K).div_const (Δ^2))
    simp only [mul_one,zero_add] at lim
    filter_upwards [lim.eventually (gt_mem_nhds Kp),eventually_ge_atTop start,
      eventually_gt_atTop 1] with T ht hT hp
    have U := bound act plans policy i gap (T-start)
    rw [show Fintype.card ι*G+(T-start) = T from Nat.add_sub_of_le hT] at U
    have logp := log_pos (by exact_mod_cast hp : 1 < (T:ℝ))
    apply (div_le_div_of_nonneg_right U logp.le).trans_lt
    convert ht using 1
    dsimp [Δ]; ring

/-- eq:BB_regret_limit, on all calendar horizons tending to infinity.
Optimal arms contribute zero even if there are ties. -/
theorem regret_limit (E : Model ι Ω P) (rank : ι ≃ Fin (Fintype.card ι)) (star : ι)
    (hbest : ∀ j, E.μ j ≤ E.μ star) {G N : ℕ} (_hN : 2 ≤ N) {c : ℝ}
    (ad : Admissible (N-1) G c) (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι (N-1))
    (policy : UniformRun E.reward G (indices E G c act) act plans P) :
    Tendsto (fun T : ℕ => calendarRegret rank P (fun j => E.μ star-E.μ j) act G T/log T) atTop
      (𝓝 (c^2*(∑ j : ι, 1/(E.μ star-E.μ j)))) := by
  let g (j : ι) := E.μ star-E.μ j
  let term (j : ι) (T : ℕ) := g j*((∫ ω, (count G act (T-Fintype.card ι*G) ω j:ℝ) ∂P)/log T)
  have each (j : ι) : Tendsto (term j) atTop (𝓝 (c^2*(1/g j))) := by
    rcases (sub_nonneg.mpr (hbest j)).eq_or_lt with hz|pos
    · simp [term,g,←hz]
    · have H := (count_limit E star j hbest ad pos act plans policy.follows).const_mul (g j)
      have iden : g j*(c^2/(E.μ star-E.μ j)^2) = c^2*(1/g j) := by
        dsimp [g]; field_simp [pos.ne']
      rw [iden] at H; exact H
  rw [mul_sum]
  apply (tendsto_finset_sum _ (fun j _ => each j)).congr'
  filter_upwards [eventually_ge_atTop (Fintype.card ι*G)] with T ht
  simp only [calendarRegret,if_neg (not_lt.mpr ht),regret,sum_div,term,g,mul_div_assoc]

end
end Journal.BB
