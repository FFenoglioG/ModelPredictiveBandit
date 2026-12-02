import Journal.BB.Regret
import Journal.NIG.Regret
import Journal.Support.FailureSeries

/-! Manuscript statement (cor:gap_independent).

\begin{corollary}[Gap independent regret]
\label{cor:gap_independent}
Consider the BB or NIG model under the assumptions of \autoref{thm:BBregret} or \autoref{thm:NIGregret}, respectively. For BB, assume fixed tuning and uniformly bounded prior masses. For NIG, fix $a$ and $G$ and consider an instance class satisfying $\max_i\Delta_i\leq\overline{\Delta}$ and $C_{1,G}\leq\overline{C}_{1,G}$ uniformly over instances and arm counts, with the tuning conditions of \autoref{thm:NIGregret} holding throughout.
Then, for every $T\geq MG$,
\begin{equation}
    R_T=\mathcal{O}\!\left(\sqrt{MT\log(T+1)}\right).
\end{equation}
The hidden constant may depend on the fixed tuning and class bounds and is independent of the individual gaps, $M$, and $T$.
\end{corollary}
-/

namespace Journal
open MeasureTheory Real Finset
noncomputable section
open Classical
variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

private lemma partition_rounds (pull bad : ℕ → Prop) (n : ℕ) :
    rounds pull n = rounds (fun t => pull t ∧ ¬bad t) n + rounds (fun t => pull t ∧ bad t) n := by
  induction n with
  | zero => simp [rounds]
  | succ n ih =>
    simp only [rounds_succ]
    by_cases H : pull n <;> by_cases B : bad n <;> simp [H,B] <;> omega

omit [Nonempty ι] in
private lemma sum_rounds (act : ℕ → ι) (event : ℕ → Prop) (n : ℕ) :
    (∑ i, rounds (fun t => act t = i ∧ event t) n) = rounds event n := by
  induction n with
  | zero => simp [rounds]
  | succ n ih =>
    simp only [rounds_succ,sum_add_distrib,ih]
    by_cases hh : event n <;> simp [hh]

/-- δ-split in the proof of cor:gap_independent. Both model proofs supply a
RunBound. All failed rounds are counted once across arms. -/
theorem RunBound.split {G n : ℕ} (hG : 0 < G) (gap : ι → ℝ) (d : ℝ)
    (hg : ∀ i, 0 ≤ gap i) (hd : ∀ i, gap i ≤ d) {act : ℕ → Ω → ι}
    {budget K : ℝ} (run : RunBound P gap G act budget K) (δ : ℝ) (hδ : 0 < δ) :
    Journal.regret P gap act G n ≤ d*(Fintype.card ι*G + Fintype.card ι + budget) +
      δ*n + K*log ((Fintype.card ι*G+n:ℕ)+1:ℝ)*Fintype.card ι/δ := by
  obtain ⟨hp,bad,L,hb,hs,hbudget,hL,hi,hK,hscores⟩ := run
  let l := log ((Fintype.card ι*G+n:ℕ)+1:ℝ)
  have hl : 0 ≤ l := log_nonneg (by norm_num; positivity)
  have d0 := (hg (Classical.arbitrary ι)).trans (hd _)
  have K0 := (integral_nonneg (μ:=P) (fun ω => sq_nonneg (L ω))).trans hK
  let g (i : ι) (t : ℕ) := {ω | act t ω=i ∧ ω ∉ bad t}
  let b (i : ι) (t : ℕ) := {ω | act t ω=i ∧ ω ∈ bad t}
  let E (e : ℕ → Set Ω) := ∫ ω, (rounds (fun t => ω ∈ e t) n : ℝ) ∂P
  have mg i t : MeasurableSet (g i t) := (hp i t).inter (hb t).compl
  have mb i t : MeasurableSet (b i t) := (hp i t).inter (hb t)
  have nonneg e : 0 ≤ E e := integral_nonneg (fun _ => Nat.cast_nonneg _)
  have pulls (i : ι) : (∫ ω, (count G act n ω i:ℝ) ∂P) = G+E (g i)+E (b i) := by
    have H (ω : Ω) : (count G act n ω i:ℝ) = (G+(rounds (fun t => ω ∈ g i t) n):ℝ) +
        rounds (fun t => ω ∈ b i t) n := by
      unfold count
      rw [partition_rounds (fun t => act t ω = i) (fun t => ω ∈ bad t) n]
      simp only [Nat.cast_add,add_assoc,g,b,Set.mem_setOf_eq]
    simp_rw [H]
    have hi : Integrable (fun ω => (G:ℝ)+rounds (fun t => ω ∈ g i t) n) P :=
      (integrable_const _).add (rounds_integrable _ (mg i) n)
    rw [integral_add hi (rounds_integrable _ (mb i) n),
      integral_add (integrable_const _) (rounds_integrable _ (mg i) n)]
    simp [E]
  have sumE (ev : ℕ → Set Ω) (me : ∀ t, MeasurableSet (ev t)) :
      (∑ i : ι, E (fun t => {ω | act t ω=i ∧ ω ∈ ev t})) = E ev := by
    unfold E
    let f := fun (i : ι) (ω : Ω) => (rounds (fun t => act t ω=i ∧ ω ∈ ev t) n:ℝ)
    have hi (i) : Integrable (f i) P :=
      rounds_integrable (fun t => {ω | act t ω=i ∧ ω ∈ ev t}) (fun t => (hp i t).inter (me t)) n
    change (∑ i, ∫ ω, f i ω ∂P) = _
    rw [←integral_finset_sum univ (fun i _ => hi i)]
    apply integral_congr_ae
    apply ae_of_all
    intro ω
    dsimp [f]
    exact_mod_cast sum_rounds (fun t => act t ω) (fun t => ω ∈ ev t) n
  have totalGood : ∑ i, E (g i) ≤ n := by
    have H := sumE (fun t => (bad t)ᶜ) (fun t => (hb t).compl)
    rw [show (∑ i, E (g i)) = _ from H]
    apply le_trans (integral_mono (rounds_integrable _ (fun t => (hb t).compl) n) (integrable_const (n:ℝ)) ?_) (by simp)
    intro ω
    apply Nat.cast_le.mpr
    exact (show ∀ p : ℕ → Prop, rounds p n ≤ n by
      intro p
      exact (card_filter_le (range n) p).trans_eq (card_range _)) _
  have totalBad : ∑ i, E (b i) ≤ budget := by
    apply (sumE bad hb).le.trans
    unfold E
    rw [expected_rounds _ hb]
    exact (hs.sum_le_tsum (range n) (fun _ _ => measureReal_nonneg)).trans hbudget
  have goodBound i (pos : 0 < gap i) : E (g i) ≤ 1 + K*l/(gap i)^2 := by
    have H : ∀ᵐ ω ∂P, (rounds (fun t => ω ∈ g i t) n : ℝ) ≤ 1 + L ω^2*l/(gap i)^2 := by
      filter_upwards [hL,hscores] with ω L0 score
      apply good_rounds_le (fun t => act t ω=i) (fun t => ω ∉ bad t) G n _ (by positivity)
      intro t ht hsel htgood
      have hh := score t htgood i hsel
      let m := (count G act t ω i:ℝ)
      have hm : 0 < m := by dsimp [m]; exact_mod_cast hG.trans_le (count_valid G act t ω i).1
      have hc : @clock ι _ G t ≤ Fintype.card ι*G+n := by unfold clock; omega
      have ht0 : 0 ≤ log ((@clock ι _ G t:ℝ)+1) := log_nonneg (by norm_num)
      have htl : log ((@clock ι _ G t:ℝ)+1) ≤ l :=
        log_le_log (by positivity) (add_le_add (Nat.cast_le.mpr hc) le_rfl)
      have sq := pow_le_pow_left₀ pos.le hh 2
      rw [mul_pow,sq_sqrt (div_nonneg ht0 hm.le),←mul_div_assoc,le_div_iff₀ hm] at sq
      rw [le_div_iff₀ (sq_pos_of_pos pos)]
      change ((G:ℝ)+rounds (fun t => act t ω=i) t)*_ ≤ _
      have hm' : m = (G:ℝ)+rounds (fun t => act t ω=i) t := by simp [m,count]
      rw [←hm',mul_comm m]
      exact sq.trans (mul_le_mul_of_nonneg_left htl (sq_nonneg _))
    apply (integral_mono_ae (rounds_integrable _ (mg i) n)
      ((integrable_const _).add ((hi.mul_const l).div_const ((gap i)^2))) H).trans
    change (∫ ω, 1 + L ω^2*l/(gap i)^2 ∂P) ≤ _
    rw [integral_add (integrable_const 1) ((hi.mul_const l).div_const _),integral_div,integral_mul_const]
    simp only [integral_const,probReal_univ,one_smul]
    gcongr
  have each (i) : gap i*(G+E (g i)+E (b i)) ≤
      d*G + δ*E (g i) + (d+K*l/δ) + d*E (b i) := by
    have badH := mul_le_mul_of_nonneg_right (hd i) (nonneg (b i))
    have warm := mul_le_mul_of_nonneg_right (hd i) (Nat.cast_nonneg (α:=ℝ) G)
    by_cases H : gap i ≤ δ
    · have goodH := mul_le_mul_of_nonneg_right H (nonneg (g i))
      linarith [div_nonneg (mul_nonneg K0 hl) hδ.le]
    · have pos := hδ.trans (lt_of_not_ge H)
      have goodH := mul_le_mul_of_nonneg_left (goodBound i pos) pos.le
      have eq : gap i*(1+K*l/(gap i)^2) = gap i+K*l/gap i := by field_simp
      rw [eq] at goodH
      have share := div_le_div_of_nonneg_left (mul_nonneg K0 hl) hδ (le_of_not_ge H)
      linarith [hd i,mul_nonneg hδ.le (nonneg (g i))]
  simp only [Journal.regret,pulls]
  apply (sum_le_sum (s:=univ) (fun i _ => each i)).trans
  simp only [sum_add_distrib,sum_const,card_univ,nsmul_eq_mul,←mul_sum]
  change _ ≤ d*(_+_+budget)+δ*n+K*l*_/δ
  linear_combination mul_le_mul_of_nonneg_left totalGood hδ.le + mul_le_mul_of_nonneg_left totalBad d0

/-- The gap-independent rate with a constant uniform in gaps, arm count, and
calendar horizon. F controls the failure budget per arm. -/
theorem gap_independent {G n : ℕ} (hG : 0 < G) (gap : ι → ℝ) (d F K : ℝ)
    (hg : ∀ i, 0 ≤ gap i) (hd : ∀ i, gap i ≤ d) (hF : 0 ≤ F) {act : ℕ → Ω → ι}
    (run : RunBound P gap G act (Fintype.card ι * F) K) :
    let M : ℝ := Fintype.card ι
    let T : ℝ := (Fintype.card ι*G+n:ℕ)
    Journal.regret P gap act G n ≤
      (d*((G:ℝ)+1+F)/sqrt (log 2) + (1+K))*sqrt (M*T*log (T+1)) := by
  let M : ℝ := Fintype.card ι
  let T : ℝ := (Fintype.card ι*G+n:ℕ)
  let l := log (T+1)
  have m0 : 0 < M := by dsimp [M]; exact_mod_cast Fintype.card_pos (α:=ι)
  have hMT : M ≤ T := by dsimp [M,T]; exact_mod_cast (by nlinarith : Fintype.card ι ≤ Fintype.card ι*G+n)
  have t0 := m0.trans_le hMT
  have m1 : 1 ≤ M := by dsimp [M]; exact_mod_cast Fintype.card_pos (α:=ι)
  have hlog : log 2 ≤ l := log_le_log (by norm_num) (by linarith)
  have l0 : 0 < l := (log_pos (by norm_num : (1:ℝ)<2)).trans_le hlog
  let δ := sqrt (M*l/T)
  let R := sqrt (M*T*l)
  have δ0 : 0 < δ := sqrt_pos.2 (by positivity)
  have hR : δ*T = R := by
    dsimp [δ,R]
    nth_rw 2 [← sqrt_sq t0.le]
    rw [←sqrt_mul (by positivity)]
    congr 1; field_simp
  have large : K*l*M/δ = K*R := by
    rw [←hR]
    have E := sq_sqrt (by positivity : 0 ≤ M*l/T)
    apply (div_eq_iff δ0.ne').2
    change _ = K*(sqrt (M*l/T)*T)*sqrt (M*l/T)
    rw [show K*(sqrt (M*l/T)*T)*sqrt (M*l/T) = K*(sqrt (M*l/T))^2*T by ring,E]
    field_simp
  have root : M*sqrt (log 2) ≤ R := by
    dsimp [R]
    nth_rw 1 [←sqrt_sq m0.le]
    rw [←sqrt_mul (sq_nonneg _)]
    apply sqrt_le_sqrt
    nlinarith [mul_le_mul_of_nonneg_left (mul_le_mul hMT hlog (log_nonneg (by norm_num : (1:ℝ)≤2)) t0.le) m0.le]
  have d0 := (hg (Classical.arbitrary ι)).trans (hd _)
  have coef := mul_nonneg d0 (by positivity : 0 ≤ (G:ℝ)+1+F)
  have warm : d*(M*G+M+M*F) ≤ d*((G:ℝ)+1+F)/sqrt (log 2)*R := by
    rw [div_mul_eq_mul_div,le_div_iff₀ (sqrt_pos.2 (log_pos (by norm_num)))]
    linear_combination mul_le_mul_of_nonneg_left root coef
  have hn : (n:ℝ) ≤ T := by dsimp [T]; exact_mod_cast (Nat.le_add_left n (Fintype.card ι*G))
  have HH := run.split (n:=n) hG gap d hg hd δ δ0
  change _ ≤ d*(M*G+M+M*F)+δ*n+K*l*M/δ at HH
  rw [large] at HH
  change _ ≤ (d*((G:ℝ)+1+F)/sqrt (log 2)+(1+K))*R
  linarith [mul_le_mul_of_nonneg_left hn δ0.le]
end
end Journal

namespace Journal
open MeasureTheory Real
noncomputable section
variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

/-- cor:gap_independent in BB. With fixed tuning, the prefactor depends only
on the common bound for prior mass. n counts rounds after warm-up. -/
theorem BB.gap_independent (E : BB.Model ι Ω P) (star : ι) (hbest : ∀ i, E.μ i ≤ E.μ star)
    (p pbar a c : ℝ) (G h n : ℕ) (hp : ∀ i, E.mass i ≤ p) (hbar : p ≤ pbar)
    (ad : BB.Admissible p h a G c) (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h)
    (policy : Follows (P:=P) (BB.indices E G c act) act plans) :
    let M : ℝ := Fintype.card ι
    let T : ℝ := (Fintype.card ι*G+n:ℕ)
    regret P (fun i => E.μ star-E.μ i) act G n ≤
      (((G:ℝ)+1+2/(2*a-2))/sqrt (log 2) + (1+(BB.K pbar h a G c)^2))*sqrt (M*T*log (T+1)) := by
  have hb : 2 < 2*a := by linarith [ad.1]
  have p0 := (add_pos (E.αpos star) (E.βpos star)).le.trans (hp star)
  have c0 : 0 ≤ c := le_trans (by
    unfold BB.threshold BB.D
    exact div_nonneg (by positivity) ad.2.2.1.le) ad.2.2.2
  have k0 : 0 ≤ BB.K p h a G c := by unfold BB.K BB.D BB.A; positivity
  have kle : BB.K p h a G c ≤ BB.K pbar h a G c := by unfold BB.K BB.D; gcongr
  have cert := (BB.run_bound E star p a c G h hp ad act plans policy).mono
    (uniform_failureBudget hb _ _) (pow_le_pow_left₀ k0 kle 2)
  have HH := Journal.gap_independent (n:=n) ad.2.1 _ 1 (2/(2*a-2)) _ (fun i => sub_nonneg.mpr (hbest i))
    (fun i => by linarith [(E.mean_unit star).2,(E.mean_unit i).1]) (div_nonneg (by norm_num) (sub_nonneg.mpr hb.le)) cert
  simpa only [one_mul] using HH

/-- cor:gap_independent in NIG. d and Kbar bound gaps and E[L²] over the
instance class. Together with a and G they determine the uniform prefactor. -/
theorem NIG.gap_independent (E : NIG.Model ι Ω P) (star : ι) (hbest : ∀ i, E.μ i ≤ E.μ star)
    (σ : NNReal) (B p a f c d Kbar : ℝ) (G h n : ℕ)
    (hσ : ∀ i, E.σ i ≤ σ) (hp : ∀ i, NIG.priorMass E i ≤ p)
    (hbias : ∀ i, NIG.priorMass E i*|NIG.location E i-E.μ i| ≤ B)
    (ad : NIG.Admissible σ B p h a G f c) (hd : ∀ i, E.μ star-E.μ i ≤ d)
    (hK : NIG.coefficient E σ B h a G c f ≤ Kbar) (act : ℕ → Ω → ι)
    (plans : ℕ → Ω → Plan ι h) (policy : Follows (P:=P) (NIG.indices E G f c act) act plans) :
    let M : ℝ := Fintype.card ι
    let T : ℝ := (Fintype.card ι*G+n:ℕ)
    regret P (fun i => E.μ star-E.μ i) act G n ≤
      (d*((G:ℝ)+1+2/(a-2))/sqrt (log 2)+(1+Kbar))*sqrt (M*T*log (T+1)) := by
  exact Journal.gap_independent ad.2.1 _ d (2/(a-2)) Kbar (fun i => sub_nonneg.mpr (hbest i))
    hd (div_nonneg (by norm_num) (sub_nonneg.mpr ad.1.le))
    ((NIG.run_bound E star σ B p a f c G h hσ hp hbias ad act plans policy).mono (uniform_failureBudget ad.1 _ _) hK)
end
end Journal
