import Journal.BB.Peeling
import Journal.BB.PlanningScores

namespace Journal.BB
open MeasureTheory ProbabilityTheory Real Filter Topology Finset
noncomputable section

/-- Sufficient exploration and warm-up, including the critical endpoint. -/
def Admissible (h G : ℕ) (c : ℝ) : Prop :=
  0 < G ∧ (h:ℝ)/2 < G ∧ 1/sqrt 2 ≤ c

def critical : ℝ := 1/sqrt 2

lemma critical_pos : 0 < critical := by unfold critical; positivity
lemma critical_sq : critical^2 = 1/2 := by
  unfold critical; rw [div_pow,sq_sqrt (by norm_num)]; norm_num

/-- Deterministic lower envelope in units of the empirical radius. -/
theorem correction_large (p : ℝ) (hp : 0 ≤ p) (h : ℕ) (c d : ℝ)
    (hc : 0 ≤ c) (hd : d < c) :
    ∃ m₀ : ℕ, ∀ m ≥ m₀, ∀ u ∈ Set.Icc (0:ℝ) p, ∀ l ≥ log 2,
      d*sqrt (l/m) ≤ -(p+h)/m + c*ratio h u m * sqrt (l/m) := by
  have grow : Tendsto (fun m : ℕ => sqrt ((m:ℝ)*log 2)) atTop atTop :=
    tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.atTop_mul_const (log_pos (by norm_num)))
  have err : Tendsto (fun m : ℕ => (p+h)/sqrt ((m:ℝ)*log 2)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop grow
  have lim := ((ratio_floor_limit h p).const_mul c).sub err
  simp only [mul_one,sub_zero] at lim
  apply eventually_atTop.mp
  filter_upwards [lim.eventually (lt_mem_nhds hd),
      (tendsto_natCast_atTop_atTop (R:=ℝ)).eventually_gt_atTop ((h:ℝ)/2)] with m coeff mh
  intro u hu l hl
  have mp : (0:ℝ) < m := by linarith [Nat.cast_nonneg (α:=ℝ) h]
  have logp : 0 < log 2 := log_pos (by norm_num)
  have root : sqrt ((m:ℝ)*log 2) ≤ m*sqrt (l/m) := by
    nth_rw 2 [← sqrt_sq mp.le]
    rw [←sqrt_mul (sq_nonneg _)]
    apply sqrt_le_sqrt
    have H := mul_le_mul_of_nonneg_left hl mp.le
    convert H using 1; field_simp
  have pos := sqrt_pos.2 (mul_pos mp logp)
  change d < c*ratioFloor h p m-(p+h)/sqrt ((m:ℝ)*log 2) at coeff
  have budget := (div_lt_iff₀ pos).mp (show (p+h)/sqrt ((m:ℝ)*log 2)<c*ratioFloor h p m-d by linarith)
  have coef := mul_le_mul_of_nonneg_left (ratio_floor_le (Nat.cast_nonneg _) mp mh hu.1 hu.2) hc
  have nonneg : 0 ≤ c*ratioFloor h p m-d := by
    have : 0 ≤ (p+h)/sqrt ((m:ℝ)*log 2) := by positivity
    linarith
  have H := mul_le_mul_of_nonneg_left root nonneg
  have clear : (p+h)/m ≤ (c*ratioFloor h p m-d)*sqrt (l/m) :=
    (div_le_iff₀ mp).mpr (by nlinarith)
  rw [neg_div]
  linarith [mul_le_mul_of_nonneg_right coef (sqrt_nonneg (l/m))]

variable {Ω ι : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable [Fintype ι] [Nonempty ι]

def score (E : Model ι Ω P) {h : ℕ} (G : ℕ) (c : ℝ) (act : ℕ → Ω → ι)
    (plans : ℕ → Ω → Plan ι h) (t : ℕ) (ω : Ω) (i : ι) :=
  marginal (indices E G c act t ω) (plans t ω) i

omit [IsProbabilityMeasure P] in
theorem score_bounds (E : Model ι Ω P) {h G : ℕ} {c p : ℝ} (hG : 0 < G)
    (hc : 0 ≤ c) (hp : ∀ i, E.mass i ≤ p) (act : ℕ → Ω → ι)
    (plans : ℕ → Ω → Plan ι h) :
    ∀ᵐ ω ∂P, ∀ t i,
      let m : ℝ := count G act t ω i
      let l := log ((@clock ι _ G t:ℝ)+1)
      let r := empirical E.reward G act t ω i
      r-(p+h)/m+c*ratio h (E.mass i) m*sqrt (l/m) ≤ score E G c act plans t ω i ∧
      score E G c act plans t ω i ≤ r+(p+h)/m+c*sqrt (l/m) := by
  filter_upwards [ae_all_iff.mpr (fun i => ae_all_iff.mpr (E.reward_unit i))] with ω unit
  intro t i
  let n (j : ι) : ℝ := count G act t ω j
  let r := empirical E.reward G act t ω
  let l := log ((@clock ι _ G t:ℝ)+1)
  have nn (j) : 0 < n j := by dsimp [n]; exact_mod_cast hG.trans_le (count_valid G act t ω j).1
  have pm (j) : 0 < E.mass j := add_pos (E.αpos j) (E.βpos j)
  have lp : 0 ≤ l := log_nonneg (by norm_num)
  have H := planning_scores (plans t ω) n E.mass E.prior r p c l nn (fun j => (pm j).le) hp
    (fun j => ⟨div_nonneg (E.αpos j).le (pm j).le,
      (div_le_one (pm j)).mpr (by unfold Model.mass; linarith [E.βpos j])⟩)
    (fun j => avg_unit _ _ (hG.trans_le (count_valid G act t ω j).1) ω (unit j)) hc lp i
  refine ⟨?_, H.2⟩
  apply le_trans _ H.1
  dsimp only
  change r i-(p+h)/n i+c*ratio h (E.mass i) (n i)*sqrt (l/n i) ≤ _
  apply le_of_eq
  unfold ratio
  rw [←mul_assoc c, mul_assoc (c*_)]
  rw [← sqrt_mul (div_nonneg (nn i).le (by linarith [pm i, nn i] : 0 ≤ E.mass i+n i+1))]
  have iden : n i/(E.mass i+n i+1)*(l/n i) = l/(E.mass i+n i+1) := by field_simp [(nn i).ne']
  rw [iden,mul_assoc]

end
end Journal.BB

namespace Journal.BB
open MeasureTheory ProbabilityTheory Real Filter Topology Finset
noncomputable section

/-- Bounded counts have a positive exploration multiplier even at the smallest
allowed warm-up. Their minimum score eventually exceeds any fixed level. -/
theorem small_counts (p : ℝ) (hp : 0 ≤ p) {h G : ℕ} {c : ℝ}
    (ad : Admissible h G c) (m₀ : ℕ) (level : ℝ) :
    ∀ᶠ k : ℕ in atTop, ∀ m ∈ Ico G m₀, ∀ u ∈ Set.Icc (0:ℝ) p,
      level ≤ -(p+h)/m + c*ratio h u m * sqrt (log (k+1)/m) := by
  apply (eventually_all_finset _).2
  intro m hm
  obtain ⟨mg,_⟩ := mem_Ico.mp hm
  have mp : (0:ℝ) < m := by exact_mod_cast ad.1.trans_le mg
  have mh : (h:ℝ)/2 < m := ad.2.1.trans_le (Nat.cast_le.mpr mg)
  have cp := critical_pos.trans_le ad.2.2
  have fac := mul_pos cp (ratio_floor_pos hp mp mh)
  have growth : Tendsto (fun k : ℕ => sqrt (log (k+1:ℝ)/m)) atTop atTop :=
    tendsto_sqrt_atTop.comp ((tendsto_log_atTop.comp
      (tendsto_atTop_add_const_right atTop 1 tendsto_natCast_atTop_atTop)).atTop_div_const mp)
  filter_upwards [(growth.const_mul_atTop fac).eventually_ge_atTop (level+(p+h)/m)] with k high
  intro u hu
  have H := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
    (ratio_floor_le (Nat.cast_nonneg _) mp mh hu.1 hu.2) cp.le) (sqrt_nonneg (log (k+1:ℝ)/m))
  change level+_ ≤ c*ratioFloor h p m*_ at high
  rw [neg_div]; linarith

variable {Ω ι : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable [Fintype ι] [Nonempty ι]

/-- The budget is chosen before the model or the number of arms. Events are
measurable unions over reward prefixes, even for an arbitrary realized plan. -/
theorem concentration_envelope.{u,v} (p : ℝ) (hp : 0 ≤ p) {h G : ℕ} {c δ : ℝ}
    (ad : Admissible h G c) (hδ : 0 ≤ δ) (slack : 0 < δ ∨ critical < c) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ {ι : Type u} {Ω : Type v} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
      {P : Measure Ω} [IsProbabilityMeasure P] (E : Model ι Ω P) (star : ι) (_cap : ∀ i, E.mass i ≤ p)
      (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h),
      ∃ bad : ℕ → Set Ω, (∀ t, MeasurableSet (bad t)) ∧
        Summable (fun t => P.real (bad t)) ∧ (∑' t, P.real (bad t)) ≤ B ∧
        ∀ᵐ ω ∂P, ∀ t, ω ∉ bad t → E.μ star-δ ≤ score E G c act plans t ω star := by
  let d := min δ (1/2)
  have d0 : 0 ≤ d := le_min hδ (by norm_num)
  have d1 : 0 < 1-d := by linarith [min_le_right δ (1/2:ℝ)]
  have strict : critical < c/(1-d) := by
    rw [lt_div_iff₀ d1]
    rcases slack with pos|gt
    · have dp : 0 < d := lt_min pos (by norm_num)
      nlinarith [mul_pos critical_pos dp, show critical ≤ c from ad.2.2]
    · nlinarith [mul_nonneg critical_pos.le d0]
  obtain ⟨s,sc,cs⟩ := exists_between strict
  obtain ⟨b,bc,bs⟩ := exists_between sc
  have b0 := critical_pos.trans bc
  have hb : 1 < 2*b^2 := by nlinarith [sq_lt_sq' (by linarith [critical_pos] : -b < critical) bc, critical_sq]
  have cp := critical_pos.trans_le ad.2.2
  have slope := (lt_div_iff₀ d1).mp cs
  obtain ⟨m₀,large⟩ := correction_large p hp h c ((1-d)*s) cp.le (by linarith)
  obtain ⟨k₀,small⟩ := eventually_atTop.mp (small_counts p hp ad m₀ 1)
  let q := 1+(s-b)^2/2
  have q1 : 1 < q := by dsimp [q]; nlinarith [sq_pos_of_pos (sub_pos.mpr bs)]
  let w (k : ℕ) := (if k < k₀ then (1:ℝ) else 0)+peelWeight b q k
  have summ : Summable w := by
    apply Summable.add _ (peel_summable hb q1)
    apply summable_of_ne_finset_zero (s:=range k₀)
    intro k hk; simp_all
  have w0 (k : ℕ) : 0 ≤ w k := by
    have := (log_pos q1).le
    have := log_nonneg (by norm_num : 1 ≤ (k+1:ℝ))
    dsimp [w,peelWeight]
    split <;> positivity
  refine ⟨∑' k, w k,tsum_nonneg w0,?_⟩
  intro ι Ω _ _ _ P _ E star cap act plans
  let time := @clock ι _ G
  let event (k : ℕ) : Set Ω := {ω | ∃ m ∈ Icc 1 k,
    s*sqrt (log (k+1)/m) < E.μ star - average (E.reward star) m ω}
  let bad (t : ℕ) : Set Ω := if time t < k₀ then Set.univ else event (time t)
  have me (t) : MeasurableSet (bad t) := by
    dsimp [bad,event]; split
    · exact MeasurableSet.univ
    · simp only [Set.setOf_exists]
      apply MeasurableSet.iUnion; intro m
      by_cases hm : m ∈ Icc 1 (time t)
      · simp only [hm,true_and]
        apply measurableSet_lt measurable_const
        exact measurable_const.sub (((range m).measurable_fun_sum fun j _ => E.measurable star j).div_const _)
      · simp [hm]
  have wt (t) : P.real (bad t) ≤ w (time t) := by
    dsimp [bad,w]; split_ifs with early
    · rw [probReal_univ]
      have := log_nonneg (by norm_num : 1 ≤ (time t+1:ℝ))
      have := (log_pos q1).le
      apply le_add_of_nonneg_right
      unfold peelWeight; positivity
    · simpa [event,q] using peel_bound E star b0 bs (time t)
  have inj : Function.Injective time := by intro x y he; dsimp [time,clock] at he; omega
  have sw := summ.comp_injective inj
  have sb := Summable.of_nonneg_of_le (fun _ => measureReal_nonneg) wt sw
  refine ⟨bad,me,sb,(sb.tsum_le_tsum wt sw).trans (tsum_comp_le_tsum_of_inj summ w0 inj),?_⟩
  filter_upwards [score_bounds E ad.1 cp.le cap act plans,
    ae_all_iff.mpr (E.reward_unit star)] with ω scores unit
  intro t good
  let m := count G act t ω star
  let k := time t
  let l := log (k+1:ℝ)
  let r := average (E.reward star) m ω
  have valid := count_valid G act t ω star
  have hmk : m ∈ Icc 1 k := mem_Icc.mpr ⟨ad.1.trans_le valid.1,valid.2⟩
  have late : ¬time t < k₀ := by intro hh; simp [bad,hh] at good
  have emp : E.μ star-r ≤ s*sqrt (l/m) := by
    apply le_of_not_gt; intro hh
    exact good (by rw [show bad t = event k from if_neg late]; exact ⟨m,hmk,hh⟩)
  have cap' : E.mass star ∈ Set.Icc (0:ℝ) p :=
    ⟨(add_pos (E.αpos star) (E.βpos star)).le,cap star⟩
  have lo := (scores t star).1
  change r-(p+h)/m+c*ratio h (E.mass star) m*sqrt (l/m) ≤ _ at lo
  apply le_trans _ lo
  have rr := avg_unit _ m (ad.1.trans_le valid.1) ω unit
  have mu := E.mean_unit star
  by_cases big : m₀ ≤ m
  · have hl : log 2 ≤ l := log_le_log (by norm_num) (by
      have hk : 1 ≤ k := Nat.succ_pos _
      exact_mod_cast (by omega : 2 ≤ k+1))
    have L := large m big _ cap' l hl
    have D := mul_le_mul_of_nonneg_left emp d1.le
    have unitdiff : E.μ star-r ≤ 1 := by linarith [rr.1,mu.2]
    have := mul_le_mul_of_nonneg_left unitdiff d0
    rw [neg_div] at L
    have dd : d ≤ δ := min_le_left ..
    nlinarith
  · have L := small k (le_of_not_gt late) m (mem_Ico.mpr ⟨valid.1,lt_of_not_ge big⟩) _ cap'
    change 1 ≤ -(p+h)/m+c*ratio h (E.mass star) m*sqrt (l/m) at L
    rw [neg_div] at L
    change 0 ≤ r ∧ r ≤ 1 at rr
    linarith [mu.2,rr.1]

/-- lem:BB_conc, also valid at δ = 0 for strictly supercritical tuning. -/
theorem concentration (E : Model ι Ω P) (star : ι) {h G : ℕ} {c δ : ℝ}
    (ad : Admissible h G c) (hδ : 0 ≤ δ) (slack : 0 < δ ∨ critical < c)
    (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h) :
    Summable (fun t => P.real {ω | score E G c act plans t ω star < E.μ star-δ}) := by
  have hp := (add_pos (E.αpos star) (E.βpos star)).le.trans (le_largest E.mass star)
  obtain ⟨_,_,env⟩ := concentration_envelope _ hp ad hδ slack
  obtain ⟨bad,_,summ,_,H⟩ := env E star (le_largest _) act plans
  apply Summable.of_nonneg_of_le (fun _ => measureReal_nonneg) _ summ
  intro t
  apply ENNReal.toReal_mono (measure_ne_top P _)
  apply measure_mono_ae
  filter_upwards [H] with ω hw
  exact fun fail => by_contra (fun hg => (not_lt_of_ge (hw t hg)) fail)

end
end Journal.BB
