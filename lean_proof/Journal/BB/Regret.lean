import Journal.BB.PlanningScores
import Journal.Support.Execution
import Journal.Common.PredictiveState

/-! Manuscript statement (thm:BBregret).

\begin{theorem}[Beta-Bernoulli Regret]\label{thm:BBregret}
Consider the MPB policy under the Beta-Bernoulli reward model, with fixed prior parameters $\alpha_i(1),\beta_i(1)>0$, warm-up length $G \geq 1$, prediction horizon $N \geq 2$, and exploration function defined in \eqref{eq:BBgamma}.
Fix $a>1$, let $h=N-1$, and denote the largest prior mass by $p_{\max}=\max_{i\in\mathcal A}\{\alpha_i(1)+\beta_i(1)\}$.
Define
\begin{subequations}
\begin{align}
    C_B &=1+\frac{p_{\max}+1}{G},\\
    D_B&=\sqrt{a}+\frac{p_{\max}}{\sqrt{G\log 2}}.
    \end{align}
\end{subequations}
Choose $c_v$ such that
\begin{subequations}
    \begin{align}
        C_B^{-1/2} &> \frac{h}{2G},\\
        c_v &\geq
        \frac{D_B+h/\sqrt{G\log 2}}
        {(C_B^{-1/2}-h/(2G))}.
    \end{align}
\end{subequations}
Then there exist finite positive constants $C_{0,B}$ and $C_{1,B}$
such that the expected cumulative regret satisfies
\begin{equation}
    R_T
    \leq C_{0,B}\sum_{i:\Delta_i>0}\Delta_i
    +C_{1,B}\log(T+1)\sum_{i:\Delta_i>0}\frac{1}{\Delta_i}.
\end{equation}
The constants are independent of $T$.
\end{theorem}
-/

namespace Journal.BB
open MeasureTheory ProbabilityTheory Finset Real
noncomputable section
variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

structure Model (ι Ω : Type*) [MeasurableSpace Ω] (P : Measure Ω) where
  reward : ι → ℕ → Ω → ℝ
  μ : ι → ℝ
  α : ι → ℝ
  β : ι → ℝ
  αpos : ∀ i, 0 < α i
  βpos : ∀ i, 0 < β i
  measurable : ∀ i j, Measurable (reward i j)
  independent : ∀ i, iIndepFun (reward i) P
  bernoulli : ∀ i j, ∀ᵐ ω ∂P, reward i j ω = 0 ∨ reward i j ω = 1
  expectation : ∀ i j, ∫ ω, reward i j ω ∂P = μ i

def Model.mass (E : Model ι Ω P) (i : ι) := E.α i + E.β i
def Model.prior (E : Model ι Ω P) (i : ι) := E.α i / E.mass i

omit [Fintype ι] [Nonempty ι] in
lemma Model.mean_unit (E : Model ι Ω P) (i : ι) : E.μ i ∈ Set.Icc (0:ℝ) 1 := by
  have unit : ∀ᵐ ω ∂P, E.reward i 0 ω ∈ Set.Icc (0:ℝ) 1 := by
    filter_upwards [E.bernoulli i 0] with ω H
    rcases H with H|H <;> simp [H]
  rw [← E.expectation i 0]
  refine ⟨integral_nonneg_of_ae (unit.mono fun _ H => H.1),?_⟩
  simpa using integral_mono_of_nonneg (unit.mono fun _ H => H.1) (integrable_const (1:ℝ))
    (unit.mono fun _ H => H.2)

def indices (E : Model ι Ω P) (G : ℕ) (c : ℝ) (act : ℕ → Ω → ι) (t : ℕ) (ω : Ω) (i : ι) :=
  index (state E.reward E.mass E.prior 1 G act t ω i) (c*sqrt (log ((@clock ι _ G t:ℝ)+1)))

omit [MeasurableSpace Ω] in
private lemma avg_unit (X : ℕ → Ω → ℝ) (n : ℕ) (hn : 0 < n) (ω : Ω)
    (H : ∀ j, X j ω ∈ Set.Icc (0:ℝ) 1) : average X n ω ∈ Set.Icc (0:ℝ) 1 := by
  have hn' : 0 < (n:ℝ) := by exact_mod_cast hn
  refine ⟨div_nonneg (sum_nonneg fun j _ => (H j).1) hn'.le, (div_le_one hn').mpr ?_⟩
  simpa using sum_le_sum (s:=range n) (fun j _ => (H j).2)

private lemma tuning {p h a G c : ℝ} (hd : 0 < denominator p h G)
    (hc : threshold p h a G ≤ c) :
    0 ≤ c/sqrt (C p G)-D p a G-A h G c := by
  have H := (div_le_iff₀ hd).mp hc
  unfold denominator at H
  unfold A
  linear_combination H

theorem run_bound (E : Model ι Ω P) (star : ι)
    (p a c : ℝ) (G h : ℕ) (hp : ∀ i, E.mass i ≤ p)
    (adm : Admissible p h a G c) (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h)
    (policy : Follows (P:=P) (indices E G c act) act plans) :
    RunBound P (fun i => E.μ star-E.μ i) G act (failureBudget (Fintype.card ι) G (2*a)) ((K p h a G c)^2) := by
  classical
  obtain ⟨ha,hG,hd,ht⟩ := adm
  have mg (i) : 0 < E.mass i := add_pos (E.αpos i) (E.βpos i)
  have priorUnit i : E.prior i ∈ Set.Icc (0:ℝ) 1 :=
    ⟨div_nonneg (E.αpos i).le (mg i).le,(div_le_one (mg i)).mpr (by unfold Model.mass; linarith [E.βpos i])⟩
  have unit i j : ∀ᵐ ω ∂P, E.reward i j ω ∈ Set.Icc (0:ℝ) 1 := by
    filter_upwards [E.bernoulli i j] with ω H
    rcases H with H|H <;> simp [H]
  have muUnit := E.mean_unit
  have p0 := (mg star).le.trans (hp star)
  have c0 : 0 ≤ c := le_trans (by unfold threshold D; positivity : 0 ≤ threshold p h a G) ht
  have K0 : 0 ≤ K p h a G c := by unfold K A D; positivity
  let time := @clock ι _ G
  let radius (t m : ℕ) := sqrt (a*log ((time t:ℝ)+1)/m)
  let bad (t : ℕ) := (good E.reward E.μ (radius t) (time t))ᶜ
  have hk (t) : 0 < time t := Nat.succ_pos _
  have conc (t : ℕ) := concentration (P:=P) E.reward E.μ E.mass E.prior E.measurable E.independent unit E.expectation
    p a ha G (time t) hG (hk t) (fun i => (mg i).le) (by
      intro i
      apply le_trans _ (hp i)
      have hd' : |E.prior i - E.μ i| ≤ 1 := abs_le.mpr
        ⟨by linarith [(priorUnit i).1,(muUnit i).2],by linarith [(priorUnit i).2,(muUnit i).1]⟩
      simpa using mul_le_mul_of_nonneg_left hd' (mg i).le)
  obtain ⟨hs,budget⟩ := bad_budget (ι:=ι) (P:=P) bad G (2*a) (by linarith) (fun t => by
    simpa [bad,radius,time,failureWeight,mul_assoc] using (conc t).1)
  have H := run_bound_of_scores (P:=P) E.μ star G act plans _ policy (by
    apply ae_of_all
    intro ω t i z hz
    exact (index_derivative _ _ _ (add_pos_of_pos_of_nonneg (mg i) (Nat.cast_nonneg _)) zero_le_one hz.1).differentiableAt)
    bad (fun t => (good_measurable _ _ _ _ E.measurable).compl) hs (fun _ => K p h a G c)
    (ae_of_all _ fun _ => K0) (integrable_const _) (by
      have allUnit := ae_all_iff.mpr (fun i => ae_all_iff.mpr (unit i))
      filter_upwards [allUnit] with ω hw
      intro t goodt
      let num := fun i => count G act t ω i
      let r := empirical E.reward G act t ω
      let m := fun i => posterior (E.mass i) (E.prior i) (num i) (r i)
      have valid := count_valid G act t ω
      have rr i : r i ∈ Set.Icc (0:ℝ) 1 := avg_unit (E.reward i) (num i) (hG.trans_le (valid i).1) ω (hw i)
      have mm i : m i ∈ Set.Icc (0:ℝ) 1 := by
        have hn : (0:ℝ) ≤ num i := Nat.cast_nonneg _
        have hh := mg i
        refine ⟨div_nonneg (add_nonneg (mul_nonneg hh.le (priorUnit i).1) (mul_nonneg hn (rr i).1)) (by positivity),?_⟩
        apply (div_le_one (add_pos_of_pos_of_nonneg hh hn)).mpr
        linarith [mul_le_mul_of_nonneg_left (priorUnit i).2 hh.le, mul_le_mul_of_nonneg_left (rr i).2 hn]
      have hgood : ω ∈ good E.reward E.μ (radius t) (time t) := not_not.mp goodt
      have scores := planning_scores (plans t ω) (fun i => (num i:ℝ)) E.mass m r E.μ p a G
        (log ((time t:ℝ)+1)) c (by exact_mod_cast hG) (fun i => Nat.cast_le.mpr (valid i).1)
        (fun i => (mg i).le) hp c0 (log_le_log (by norm_num) (by exact_mod_cast (show 2 ≤ time t+1 by have := hk t; omega)))
        mm rr (fun i => (conc t).2 ω hgood i (num i) (valid i).1 (valid i).2)
      exact ⟨(le_add_of_nonneg_right (mul_nonneg (tuning hd ht) (sqrt_nonneg _))).trans (scores star).1,
        fun i => (scores i).2⟩)
  exact H _ _ budget (by simp)

/-- thm:BBregret. With T = M G + n these are the two constants identified
in the appendix. The sum uses 1/0 = 0 to omit optimal arms. -/
theorem regret_bound (E : Model ι Ω P) (star : ι) (hbest : ∀ i, E.μ i ≤ E.μ star)
    (p a c : ℝ) (G h : ℕ) (hp : ∀ i, E.mass i ≤ p)
    (adm : Admissible p h a G c) (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h)
    (policy : Follows (P:=P) (indices E G c act) act plans) (n : ℕ) :
    regret P (fun i => E.μ star-E.μ i) act G n ≤
      (G+1+failureBudget (Fintype.card ι) G (2*a))*(∑ i : ι, (E.μ star-E.μ i)) +
      (K p h a G c)^2*log ((Fintype.card ι*G+n:ℕ)+1:ℝ)*(∑ i, 1/(E.μ star-E.μ i)) := by
  exact (run_bound E star p a c G h hp adm act plans policy).regret hbest adm.2.1 n
end
end Journal.BB

namespace Journal.BB
open MeasureTheory Real
noncomputable section
/-- thm:BBregret for the precise conditional-uniform policy, positive constants
chosen before T, the maximum prior mass, and all calendar horizons. -/
theorem paper_regret {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
    {P : Measure Ω} [IsProbabilityMeasure P] (E : Model ι Ω P)
    (rank : ι ≃ Fin (Fintype.card ι)) (star : ι) (hbest : ∀ i, E.μ i ≤ E.μ star)
    (a c : ℝ) (G N : ℕ) (_hN : 2 ≤ N)
    (adm : Admissible (largest E.mass) (N-1:ℕ) a G c) :
    ∃ C₀ C₁ : ℝ, 0 < C₀ ∧ 0 < C₁ ∧
      ∀ (act : ℕ → Ω → ι) (q : ℕ → Ω → Plan ι (N-1)),
      UniformRun E.reward G (indices E G c act) act q P → ∀ T : ℕ,
      calendarRegret rank P (fun i => E.μ star-E.μ i) act G T ≤
        C₀*(∑ i : ι, (E.μ star-E.μ i))+C₁*log ((T:ℝ)+1)*(∑ i, 1/(E.μ star-E.μ i)) := by
  let p := largest E.mass
  let C₀ := (G:ℝ)+1+failureBudget (Fintype.card ι) G (2*a)
  let C₁ := (K p (N-1:ℕ) a G c)^2
  have posG := adm.2.1
  have budget := failureBudget_nonneg (Fintype.card ι) G (2*a)
  have p0 := (add_pos (E.αpos star) (E.βpos star)).le.trans (le_largest E.mass star)
  have c0 : 0 ≤ c := le_trans (by
    unfold threshold D
    exact div_nonneg (by positivity) adm.2.2.1.le) adm.2.2.2
  have hK : 0 < C₁ := by
    have ha := adm.1
    have P0 : 0 ≤ p := p0
    have a0 : 0 < a := by linarith
    dsimp [C₁,K,A,D]
    positivity
  refine ⟨C₀,C₁,by dsimp [C₀]; positivity,hK,?_⟩
  intro act q policy T
  apply calendar_bound rank _ (fun i => sub_nonneg.mpr (hbest i)) act G T C₀ C₁
    (by dsimp [C₀]; linarith) hK.le
  exact regret_bound E star hbest p a c G (N-1) (le_largest _) adm act q policy.follows
end
end Journal.BB
