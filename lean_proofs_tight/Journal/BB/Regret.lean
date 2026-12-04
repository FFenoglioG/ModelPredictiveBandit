import Journal.BB.Counting

namespace Journal.BB
open Real Finset MeasureTheory
noncomputable section

/-- A good selected count satisfies the threshold in the proof of thm:BBregret.
The bias allowance is charged once; the remaining radius has coefficient c. -/
theorem selected_count_le {m Δ ε p h c l : ℝ} (hm : 0 < m) (hΔ : 0 < Δ)
    (he : 0 < ε) (he' : ε < 1/3) (hl : 0 ≤ l)
    (hs : Δ ≤ 2*ε*Δ + (p+h)/m + c*sqrt (l/m)) :
    m ≤ max ((p+h)/(ε*Δ)) (c^2*l/((1-3*ε)^2*Δ^2)) := by
  by_cases small : m ≤ (p+h)/(ε*Δ)
  · exact small.trans (le_max_left ..)
  apply le_trans _ (le_max_right ..)
  have H := (div_lt_iff₀ (mul_pos he hΔ)).mp (lt_of_not_ge small)
  have bias : (p+h)/m ≤ ε*Δ := (div_le_iff₀ hm).mpr (by linarith)
  have pos : 0 < 1-3*ε := by linarith
  have rad : (1-3*ε)*Δ ≤ c*sqrt (l/m) := by linarith
  have sq := pow_le_pow_left₀ (mul_nonneg pos.le hΔ.le) rad 2
  rw [mul_pow,mul_pow, sq_sqrt (div_nonneg hl hm.le), ← mul_div_assoc, le_div_iff₀ hm] at sq
  rw [le_div_iff₀ (mul_pos (sq_pos_of_pos pos) (sq_pos_of_pos hΔ))]
  linarith

end
end Journal.BB

namespace Journal.BB
open Real Finset MeasureTheory Filter Topology
noncomputable section
open Classical
variable {Ω ι : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable [Fintype ι] [Nonempty ι]

omit [Nonempty ι] [IsProbabilityMeasure P] in
theorem selected_score (E : Model ι Ω P) {h G : ℕ} {c : ℝ} (act : ℕ → Ω → ι)
    (plans : ℕ → Ω → Plan ι h) (policy : Follows (P:=P) (indices E G c act) act plans) :
    ∀ᵐ ω ∂P, ∀ t i, score E G c act plans t ω i ≤ score E G c act plans t ω (act t ω) := by
  filter_upwards [policy.2] with ω ho
  intro t
  apply (marginal_score _ _ (ho t).1 ?_).2 _ (mem_filter.mp (ho t).2).2
  intro j z hz
  exact (index_derivative _ _ _ (add_pos_of_pos_of_nonneg (add_pos (E.αpos j) (E.βpos j))
    (Nat.cast_nonneg _)) zero_le_one hz.1).differentiableAt

omit [MeasurableSpace Ω] in
theorem count_le_calendar (G n : ℕ) (act : ℕ → Ω → ι) (i : ι) (ω : Ω) :
    count G act n ω i ≤ Fintype.card ι*G+n := by
  have H : rounds (fun t => act t ω=i) n ≤ n := by simpa [rounds] using card_filter_le (range n) (fun t => act t ω=i)
  have M := Fintype.card_pos (α:=ι)
  unfold count; nlinarith

theorem finite_count (E : Model ι Ω P) (star i : ι) {h G : ℕ} {c p ε δ : ℝ}
    (ad : Admissible h G c) (cap : ∀ j, E.mass j ≤ p) (pos : 0 < E.μ star-E.μ i)
    (he : 0 < ε) (he' : ε < 1/3) (hd : δ ≤ ε*(E.μ star-E.μ i))
    (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h)
    (policy : Follows (P:=P) (indices E G c act) act plans)
    (bad : ℕ → Set Ω) (me : ∀ t, MeasurableSet (bad t)) (summ : Summable (fun t => P.real (bad t)))
    (best : ∀ᵐ ω ∂P, ∀ t, ω ∉ bad t → E.μ star-δ ≤ score E G c act plans t ω star)
    (n : ℕ) :
    let Δ := E.μ star-E.μ i
    let l := log ((Fintype.card ι*G+n:ℕ)+1:ℝ)
    (∫ ω, (count G act n ω i : ℝ) ∂P) ≤
      G+2+(∑' t, P.real (bad t))+
      ((p+h)/ε+1/(2*ε^2)+(c^2/(1-3*ε)^2)*l)/Δ^2 := by
  intro Δ l
  let T := Fintype.card ι*G+n
  let high (m : ℕ) := {ω | ε*Δ < average (E.reward i) m ω-E.μ i}
  let threshold := max ((p+h)/(ε*Δ)) (c^2*l/((1-3*ε)^2*Δ^2))
  have cp := critical_pos.trans_le ad.2.2
  have p0 := (add_pos (E.αpos i) (E.βpos i)).le.trans (cap i)
  have hl : 0 ≤ l := log_nonneg (by norm_num; positivity)
  have u0 : 0 ≤ threshold := (by positivity : 0 ≤ (p+(h:ℝ))/(ε*Δ)).trans (le_max_left ..)
  have mh (m : ℕ) : MeasurableSet (high m) := by
    apply measurableSet_lt measurable_const
    exact (((range m).measurable_fun_sum fun j _ => E.measurable i j).div_const _).sub_const _
  have path : ∀ᵐ ω ∂P, (count G act n ω i:ℝ) ≤
      ((G:ℝ)+1+threshold) + (rounds (fun t => ω ∈ bad t) n:ℝ) +
      (rounds (fun m => ω ∈ high m) (G+n):ℝ) := by
    filter_upwards [best,score_bounds E ad.1 cp.le cap act plans,selected_score E act plans policy]
      with ω lower bounds sel
    let pull (t : ℕ) := act t ω=i
    let H (t : ℕ) := ω ∈ high (count G act t ω i)
    let good (t : ℕ) := ω ∉ bad t ∧ ¬H t
    have split := rounds_three pull good (fun t => ω ∈ bad t) H n (by
      intro t _; by_cases f : ω ∈ bad t <;> by_cases b : H t <;> simp [good, *])
    have highs := high_pulls_le pull (fun m => ω ∈ high m) G n
    have gs := good_rounds_le pull good G n threshold u0 (by
      intro t ht selected hg
      let m := count G act t ω i
      let L := log ((@clock ι _ G t:ℝ)+1)
      have mm : 0 < (m:ℝ) := by exact_mod_cast ad.1.trans_le (count_valid G act t ω i).1
      have L0 : 0 ≤ L := log_nonneg (by norm_num)
      have L₁ : L ≤ l := log_le_log (by positivity) (by
        have K : @clock ι _ G t ≤ T := by dsimp [clock,T]; omega
        exact_mod_cast Nat.add_le_add_right K 1)
      have opt := lower t hg.1
      have upper := (bounds t i).2
      have S := sel t star
      rw [show act t ω = i from selected] at S
      have emp : empirical E.reward G act t ω i-E.μ i ≤ ε*Δ := le_of_not_gt hg.2
      have gap : Δ ≤ 2*ε*Δ+(p+h)/m+c*sqrt (L/m) := by
        change _ ≤ empirical E.reward G act t ω i+_+_ at upper
        change _ ≤ empirical E.reward G act t ω i + (p+h)/m+c*sqrt (L/m) at upper
        dsimp [Δ] at emp ⊢
        linarith
      have hh := selected_count_le mm pos he he' L0 gap
      change ((G:ℝ)+rounds pull t) ≤ _
      rw [←Nat.cast_add]
      apply hh.trans
      dsimp [threshold]; gcongr)
    change ((G+rounds pull n:ℕ):ℝ) ≤ _
    change rounds (fun t => pull t ∧ H t) n ≤ _ at highs
    push_cast
    have split' := Nat.cast_le (α:=ℝ) |>.mpr split
    push_cast at split'
    linarith [Nat.cast_le (α:=ℝ) |>.mpr highs]
  have ic : Integrable (fun ω => (count G act n ω i:ℝ)) P := by
    simpa [count] using (integrable_const (μ:=P) (G:ℝ)).add (rounds_integrable _ (policy.1 i) n)
  have ib := rounds_integrable (P:=P) bad me n
  have ih := rounds_integrable (P:=P) high mh (G+n)
  have bound := integral_mono_ae ic (((integrable_const _).add ib).add ih) path
  simp only [Pi.add_apply] at bound
  rw [integral_add (f:=fun ω => (G:ℝ)+1+threshold+(rounds (fun t => ω ∈ bad t) n:ℝ)) ((integrable_const _).add ib) ih,
    integral_add (integrable_const _) ib,expected_rounds bad me] at bound
  simp only [integral_const,probReal_univ,one_smul] at bound
  have badsum := summ.sum_le_tsum (range n) (fun _ _ => measureReal_nonneg)
  have hh := high_prefix_budget E i (mul_pos he pos) (G+n)
  have unit : Δ ≤ 1 := by dsimp [Δ]; linarith [(E.mean_unit star).2,(E.mean_unit i).1]
  have pp : 0 ≤ p+h := by positivity
  have prior : (p+h)/(ε*Δ) ≤ ((p+h)/ε)/Δ^2 := by
    rw [le_div_iff₀ (sq_pos_of_pos pos)]
    have iden : (p+h)/(ε*Δ)*Δ^2 = (p+h)/ε*Δ := by field_simp
    rw [iden]; simpa using mul_le_mul_of_nonneg_left unit (div_nonneg pp he.le)
  have coeff : c^2*l/((1-3*ε)^2*Δ^2) = (c^2/(1-3*ε)^2)*l/Δ^2 := by rw [←div_div,div_mul_eq_mul_div]
  have both : threshold ≤ ((p+h)/ε)/Δ^2+(c^2/(1-3*ε)^2)*l/Δ^2 := by
    apply max_le (prior.trans (le_add_of_nonneg_right (by positivity))) _
    rw [coeff]; exact le_add_of_nonneg_left (by positivity)
  have iid : 1/(2*(ε*Δ)^2) = (1/(2*ε^2))/Δ^2 := by rw [mul_pow,div_div,mul_assoc]
  rw [iid] at hh
  change _ ≤ (G:ℝ)+1+threshold+_+∫ ω, (rounds (fun m => ε*Δ < average (E.reward i) m ω-E.μ i) (G+n):ℝ) ∂P at bound
  rw [add_div,add_div]
  linarith

end
end Journal.BB

namespace Journal.BB
open Real MeasureTheory Filter Topology Finset
noncomputable section

/-- Absorb the finite-prefix terms into the strict slack in C₁, at a
calendar horizon chosen independently of gaps and arm count. -/
theorem count_constants {h : ℕ} {p c K : ℝ} (hK : c^2 < K) :
    ∃ (ε : ℝ) (T₀ : ℕ), 0 < ε ∧ ε < 1/3 ∧ ∀ T ≥ T₀,
      (p+h)/ε+1/(2*ε^2)+(c^2/(1-3*ε)^2)*log (T+1:ℝ) ≤ K*log (T+1:ℝ) := by
  have cont : ContinuousAt (fun e : ℝ => c^2/(1-3*e)^2) 0 :=
    continuousAt_const.div (by fun_prop) (by norm_num)
  have A := cont.eventually (gt_mem_nhds (show c^2/(1-3*(0:ℝ))^2 < K by simpa using hK))
  have small := (A.and (gt_mem_nhds (by norm_num : (0:ℝ)<1/3))).filter_mono (nhdsWithin_le_nhds (s:=Set.Ioi 0))
  obtain ⟨ε,⟨heK,he'⟩,he⟩ := (small.and (self_mem_nhdsWithin (α:=ℝ) (a:=0) (s:=Set.Ioi 0))).exists
  have grow : Tendsto (fun n : ℕ => log (n+1:ℝ)) atTop atTop :=
    tendsto_log_atTop.comp (tendsto_atTop_add_const_right atTop 1 tendsto_natCast_atTop_atTop)
  obtain ⟨T₀,H⟩ := eventually_atTop.mp (grow.eventually_ge_atTop
    (((p+h)/ε+1/(2*ε^2))/(K-c^2/(1-3*ε)^2)))
  refine ⟨ε,T₀,he,he',?_⟩
  intro T ht
  have H' := (div_le_iff₀ (sub_pos.mpr heK)).mp (H T ht)
  linarith

variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

/-- Expected pull counts after warm-up with a uniform cutoff for small T. -/
theorem count_bound_of_budget (E : Model ι Ω P) (star i : ι) {h G : ℕ} {c p K ε δ B : ℝ}
    (ad : Admissible h G c) (cap : ∀ j, E.mass j ≤ p) (pos : 0 < E.μ star-E.μ i)
    (hK : 0 ≤ K) (he : 0 < ε) (he' : ε < 1/3) (hd : δ ≤ ε*(E.μ star-E.μ i))
    (T₀ : ℕ) (cut : ∀ T ≥ T₀, (p+h)/ε+1/(2*ε^2)+(c^2/(1-3*ε)^2)*log (T+1:ℝ) ≤ K*log (T+1:ℝ))
    (B0 : 0 ≤ B) (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h)
    (policy : Follows (P:=P) (indices E G c act) act plans)
    (bad : ℕ → Set Ω) (me : ∀ t, MeasurableSet (bad t)) (summ : Summable (fun t => P.real (bad t)))
    (budget : (∑' t, P.real (bad t)) ≤ B)
    (best : ∀ᵐ ω ∂P, ∀ t, ω ∉ bad t → E.μ star-δ ≤ score E G c act plans t ω star) (n : ℕ) :
    let T := Fintype.card ι*G+n
    (∫ ω, (count G act n ω i:ℝ) ∂P) ≤ (G:ℝ)+2+B+T₀+K*log (T+1)/(E.μ star-E.μ i)^2 := by
  intro T
  by_cases big : T₀ ≤ T
  · have H := finite_count E star i ad cap pos he he' hd act plans policy bad me summ best n
    dsimp only at H
    exact H.trans (add_le_add (by linarith [Nat.cast_nonneg (α:=ℝ) T₀])
      (div_le_div_of_nonneg_right (cut T big) (sq_nonneg _)))
  · have ic : Integrable (fun ω => (count G act n ω i:ℝ)) P := by
      simpa [count] using (integrable_const (μ:=P) (G:ℝ)).add (rounds_integrable _ (policy.1 i) n)
    have H := integral_mono ic (integrable_const (μ:=P) (T:ℝ))
      (fun ω => Nat.cast_le.mpr (count_le_calendar G n act i ω))
    simp only [integral_const,probReal_univ,one_smul] at H
    have H' : (T:ℝ) < T₀ := Nat.cast_lt.mpr (lt_of_not_ge big)
    have hl := log_nonneg (by norm_num : 1 ≤ (T+1:ℝ))
    linarith [div_nonneg (mul_nonneg hK hl) (sq_nonneg (E.μ star-E.μ i)),Nat.cast_nonneg (α:=ℝ) G]

/-- Strict tuning gives a single additive count constant across all arm
types, reward laws, priors below p, and admissible executions. -/
theorem uniform_counts.{u,v} {h G : ℕ} {p c K : ℝ} (hp : 0 ≤ p) (ad : Admissible h G c)
    (strict : critical < c) (hK : c^2 < K) :
    ∃ C : ℝ, (G:ℝ) ≤ C ∧ 0 < C ∧
    ∀ {ι : Type u} {Ω : Type v} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
      {P : Measure Ω} [IsProbabilityMeasure P] (E : Model ι Ω P) (_cap : ∀ i, E.mass i ≤ p)
      (star : ι) (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h),
      Follows (P:=P) (indices E G c act) act plans → ∀ i, 0 < E.μ star-E.μ i → ∀ n : ℕ,
      (∫ ω, (count G act n ω i:ℝ) ∂P) ≤ C+K*log ((Fintype.card ι*G+n:ℕ)+1:ℝ)/(E.μ star-E.μ i)^2 := by
  obtain ⟨ε,T₀,he,he',cut⟩ := count_constants (p:=p) (h:=h) hK
  obtain ⟨B,B0,H⟩ := concentration_envelope.{u,v} p hp ad (le_refl 0) (Or.inr strict)
  refine ⟨(G:ℝ)+2+B+T₀,by linarith [Nat.cast_nonneg (α:=ℝ) T₀],by positivity,?_⟩
  intro ι Ω _ _ _ P _ E cap star act plans policy i pos
  obtain ⟨bad,me,summ,budget,best⟩ := H E star cap act plans
  exact count_bound_of_budget E star i ad cap pos ((sq_nonneg c).trans hK.le) he he'
    (mul_pos he pos).le T₀ cut B0 act plans policy bad me summ budget best

theorem instance_counts (E : Model ι Ω P) (star : ι) {h G : ℕ} {c K : ℝ}
    (ad : Admissible h G c) (hK : c^2 < K) :
    ∃ C : ℝ, (G:ℝ) ≤ C ∧ 0 < C ∧
    ∀ (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h),
      Follows (P:=P) (indices E G c act) act plans → ∀ i, 0 < E.μ star-E.μ i → ∀ n : ℕ,
      (∫ ω, (count G act n ω i:ℝ) ∂P) ≤ C+K*log ((Fintype.card ι*G+n:ℕ)+1:ℝ)/(E.μ star-E.μ i)^2 := by
  classical
  let p := largest E.mass
  have hp : 0 ≤ p := (add_pos (E.αpos star) (E.βpos star)).le.trans (le_largest E.mass star)
  obtain ⟨ε,T₀,he,he',cut⟩ := count_constants (p:=p) (h:=h) hK
  let d (i : ι) := if 0 < E.μ star-E.μ i then ε*(E.μ star-E.μ i) else 1
  have dp (i) : 0 < d i := by dsimp [d]; split <;> positivity
  let δ := -largest (fun i => -d i)
  have small (i) : δ ≤ d i := neg_le.mp (by simpa [δ] using le_largest (fun j => -d j) i)
  have posδ : 0 < δ := by
    obtain ⟨j,_,hj⟩ := exists_mem_eq_sup' univ_nonempty (fun j => -d j)
    simpa [δ,largest,hj] using dp j
  obtain ⟨B,B0,H⟩ := concentration_envelope p hp ad posδ.le (Or.inl posδ)
  refine ⟨(G:ℝ)+2+B+T₀,by linarith [Nat.cast_nonneg (α:=ℝ) T₀],by positivity,?_⟩
  intro act plans policy i pos
  obtain ⟨bad,me,summ,budget,best⟩ := H E star (le_largest _) act plans
  exact count_bound_of_budget E star i ad (le_largest _) pos ((sq_nonneg c).trans hK.le) he he'
    (by simpa only [d,if_pos pos] using small i) T₀ cut B0 act plans policy bad me summ budget best

/-- thm:BBregret for every calendar horizon, including a partial warm-up. -/
theorem paper_regret (E : Model ι Ω P) (rank : ι ≃ Fin (Fintype.card ι)) (star : ι)
    (hbest : ∀ i, E.μ i ≤ E.μ star) {G N : ℕ} (_hN : 2 ≤ N) {c K : ℝ}
    (ad : Admissible (N-1) G c) (hK : c^2 < K) :
    ∃ C : ℝ, 0 < C ∧ ∀ (act : ℕ → Ω → ι) (q : ℕ → Ω → Plan ι (N-1)),
      UniformRun E.reward G (indices E G c act) act q P → ∀ T : ℕ,
      calendarRegret rank P (fun i => E.μ star-E.μ i) act G T ≤
        C*(∑ i : ι, (E.μ star-E.μ i))+K*log (T+1)*(∑ i, 1/(E.μ star-E.μ i)) := by
  obtain ⟨C,cG,c0,H⟩ := instance_counts E star ad hK
  refine ⟨C,c0,?_⟩
  intro act q policy T
  apply calendar_bound rank _ (fun i => sub_nonneg.mpr (hbest i)) act G T C K cG ((sq_nonneg c).trans hK.le)
  intro n
  exact sum_regret _ star hbest G n act _ _ _ (fun i hi => H act q policy.follows i hi n)

end
end Journal.BB

namespace Journal.BB
open Real MeasureTheory Finset

/-- Uniform-constant clause of thm:BBregret. The additive constant is fixed
before the arm type, the probability space, and the bandit instance. -/
theorem uniform_regret.{u,v} {h G : ℕ} {p c K : ℝ} (hp : 0 ≤ p) (ad : Admissible h G c)
    (strict : critical < c) (hK : c^2 < K) :
    ∃ C : ℝ, 0 < C ∧
    ∀ {ι : Type u} {Ω : Type v} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
      {P : Measure Ω} [IsProbabilityMeasure P] (E : Model ι Ω P), (∀ i, E.mass i ≤ p) →
      ∀ (rank : ι ≃ Fin (Fintype.card ι)) (star : ι), (∀ i, E.μ i ≤ E.μ star) →
      ∀ (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h),
      UniformRun E.reward G (indices E G c act) act plans P → ∀ T : ℕ,
      calendarRegret rank P (fun i => E.μ star-E.μ i) act G T ≤
        C*(∑ i : ι, (E.μ star-E.μ i))+K*log (T+1)*(∑ i : ι, 1/(E.μ star-E.μ i)) := by
  obtain ⟨C,cG,c0,H⟩ := uniform_counts.{u,v} hp ad strict hK
  refine ⟨C,c0,?_⟩
  intro ι Ω _ _ _ P _ E cap rank star hbest act plans policy T
  apply calendar_bound rank _ (fun i => sub_nonneg.mpr (hbest i)) act G T C K cG ((sq_nonneg c).trans hK.le)
  intro n
  exact sum_regret _ star hbest G n act _ _ _ (fun i hi => H E cap star act plans policy.follows i hi n)

end Journal.BB
