import Journal.NIG.PlanningScores
import Journal.NIG.ScaleEnvelope
import Journal.Support.Execution

/-! Manuscript statement (thm:NIGregret).

\begin{theorem}[Normal-Inverse-Gamma Regret]\label{thm:NIGregret}
Consider the MPB policy under the Normal-Inverse-Gamma reward model, with fixed prior parameters satisfying
$\kappa_i(1)>0$, $\alpha_i(1)>1$, and $\beta_i(1)>0$, warm-up length $G \geq 1$, prediction horizon $N \geq 2$, and exploration function defined in \eqref{eq:NIGgamma}.
Fix $a>2$, let $h = N-1$, and define
\begin{subequations}
    \begin{align}
        p&=\max_{i\in\mathcal A}\kappa_i(1),\\
        D&=\sqrt{2a}\max_{i\in\mathcal A}\sigma_i
        +\frac{
            \max_{i\in\mathcal A}
            \kappa_i(1)|m_i(1)-\mu_i|
        }{\sqrt{G\log 2}},
    \end{align}
\end{subequations}
where $\mu_i$ and $\sigma_i$ are the true reward mean and standard deviation of arm $i$.
Choose $c$ such that
\begin{subequations}
    \begin{align}
        G &> \frac{h}{2},\\
        c &\geq
        \frac{D(1+2h/G)\sqrt{1+p/G}}
        {\underline{\sigma}(1-h/(2G))}.
    \end{align}
\end{subequations}
Then there exist positive constants $C_{0,G}$ and $C_{1,G}$, for which the expected cumulative regret satisfies
\begin{equation}
    R_T \leq C_{0,G}\sum_{i:\Delta_i>0}\Delta_i
    +C_{1,G}\log(T+1)\sum_{i:\Delta_i>0}\frac{1}{\Delta_i}.
\end{equation}
The constants are independent of $T$.
\end{theorem}
-/

namespace Journal.NIG
open Real MeasureTheory ProbabilityTheory Finset
noncomputable section
open Classical
variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

def priorMass (E : Model ι Ω P) (i : ι) := (E.prior i).κ
def location (E : Model ι Ω P) (i : ι) := (E.prior i).m

def scale (E : Model ι Ω P) (floor : ℝ) (G : ℕ) (act : ℕ → Ω → ι) (t : ℕ) (ω : Ω) :=
  let s := fun i => estimatedScale E i (count G act t ω i) ω
  let m := fun i => (state E.reward (priorMass E) (location E) 0 G act t ω i).mean
  max floor (s (leader m s))

def indices (E : Model ι Ω P) (G : ℕ) (floor c : ℝ) (act : ℕ → Ω → ι) (t : ℕ) (ω : Ω) (i : ι) :=
  index (state E.reward (priorMass E) (location E) 0 G act t ω i)
    (c * scale E floor G act t ω * sqrt (log ((@clock ι _ G t:ℝ)+1)))

def Admissible (σ B p h a : ℝ) (G : ℕ) (floor c : ℝ) : Prop :=
  2 < a ∧ 0 < G ∧ h/2 < G ∧ 0 < floor ∧ threshold σ B p h a G floor ≤ c

def coefficient (E : Model ι Ω P) (σ B h a G c floor : ℝ) :=
  ∫ ω, (L σ B h a G c (envelope E floor ω))^2 ∂P

lemma optimism {σ B p h a G floor c : ℝ} (hf : 0 < floor) (hη : eta h G < 1)
    (hC : 0 < C p G) (ht : threshold σ B p h a G floor ≤ c) :
    0 ≤ (1-eta h G)*c*floor/sqrt (C p G)-A σ B h a G := by
  have H := (div_le_iff₀ (mul_pos hf (sub_pos.mpr hη))).mp ht
  apply sub_nonneg.mpr
  apply (le_div_iff₀ (sqrt_pos.2 hC)).mpr
  linear_combination H

theorem run_bound (E : Model ι Ω P) (star : ι)
    (σ : NNReal) (B p a floor c : ℝ) (G h : ℕ)
    (hσ : ∀ i, E.σ i ≤ σ) (hp : ∀ i, priorMass E i ≤ p)
    (hbias : ∀ i, priorMass E i*|location E i-E.μ i| ≤ B)
    (adm : Admissible σ B p h a G floor c)
    (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h)
    (policy : Follows (P:=P) (indices E G floor c act) act plans) :
    RunBound P (fun i => E.μ star-E.μ i) G act (failureBudget (Fintype.card ι) G a) (coefficient E σ B h a G c floor) := by
  classical
  obtain ⟨ha,hG,hfeas,hf,ht⟩ := adm
  have hg : (0:ℝ) < G := by exact_mod_cast hG
  have hη : eta h G < 1 := (div_lt_one (by positivity)).mpr (by linarith)
  have p0 := (E.precision star).le.trans (hp star)
  have B0 := (mul_nonneg (E.precision star).le (abs_nonneg _)).trans (hbias star)
  have σ0 := (E.σpos star).trans_le (hσ star)
  have hC : 0 < C p G := by unfold C; positivity
  have a0 : 0 ≤ A σ B h a G := by unfold A D; positivity
  have c0 : 0 ≤ c := le_trans (div_nonneg (mul_nonneg a0 (sqrt_nonneg _))
    (mul_nonneg hf.le (sub_nonneg.mpr hη.le))) ht
  let time := @clock ι _ G
  let radius (t m : ℕ) := (σ:ℝ)*sqrt (2*a*log ((time t:ℝ)+1)/m)
  let bad (t : ℕ) := (good E.reward E.μ (radius t) (time t))ᶜ
  have xm i j : Measurable (E.reward i j) :=
    ((E.measurable i j).const_mul (E.σ i:ℝ)).const_add (E.μ i)
  have xi i : iIndepFun (E.reward i) P := (E.independent i).comp
    (fun _ x => E.μ i+(E.σ i:ℝ)*x) (fun _ => by fun_prop)
  have law i j : P.map (fun ω => E.reward i j ω-E.μ i) = gaussianReal 0 (E.σ i^2) := by
    have H := gaussianReal_const_mul (show HasLaw (E.noise i j) (gaussianReal 0 1) P from
      ⟨(E.measurable i j).aemeasurable,E.law i j⟩) (E.σ i : ℝ)
    simpa [Model.reward] using H.map_eq
  have conc (t : ℕ) := concentration (P:=P) E.reward E.μ (priorMass E) (location E)
    (fun i => (E.σ i)^2) xm xi law σ σ0 (fun i => pow_le_pow_left' (hσ i) _) B a ha G (time t) hG
    (Nat.succ_pos _) (fun i => (E.precision i).le) hbias
  obtain ⟨hs,budget⟩ := bad_budget (ι:=ι) (P:=P) bad G a ha (fun t => by
    simpa [bad,radius,time,failureWeight,mul_assoc] using (conc t).1)
  obtain ⟨_,env4,envBound⟩ := scale_envelope E floor hf.le
  let coeff := fun ω => L σ B h a G c (envelope E floor ω)
  have cpos ω : 0 ≤ coeff ω := by
    have hH := hf.le.trans (le_max_left floor (rawScale E ω))
    have η0 : 0 ≤ eta h G := by unfold eta; positivity
    exact add_nonneg a0 (mul_nonneg (mul_nonneg c0 hH) (by linarith))
  have H := run_bound_of_scores (P:=P) E.μ star G act plans _ policy (by
    apply ae_of_all
    intro ω t i z hz
    exact (index_derivative _ _ _ (add_pos_of_pos_of_nonneg (E.precision i) (Nat.cast_nonneg _)) le_rfl hz.1).differentiableAt)
    bad (fun t => (good_measurable _ _ _ _ xm).compl) hs coeff (ae_of_all _ cpos)
    (coefficient_integrable env4 _ _ _ _ _ _) (by
      filter_upwards [envBound] with ω envCap
      intro t goodt
      let num := fun i => count G act t ω i
      let r := empirical E.reward G act t ω
      let m := fun i => posterior (priorMass E i) (location E i) (num i) (r i)
      let Z := scale E floor G act t ω
      let v := fun i => estimatedScale E i (num i) ω
      have valid := count_valid G act t ω
      have cap : Z ≤ envelope E floor ω := (envCap (leader m v) _ (hG.trans_le (valid _).1)).2
      have goodω : ω ∈ good E.reward E.μ (radius t) (time t) := not_not.mp goodt
      have errors i := (conc t).2 ω goodω i (num i) (valid i).1 (valid i).2
      have scores := planning_scores (plans t ω) (fun i => (num i:ℝ)) (priorMass E) m r E.μ p σ B a G
        (log ((time t:ℝ)+1)) c floor Z (envelope E floor ω) hg
        (fun i => Nat.cast_le.mpr (valid i).1) (fun i => (E.precision i).le) hp c0 hf (le_max_left _ _) cap
        (log_nonneg (by norm_num)) hη (fun i => (errors i).2) (fun i => (errors i).1)
      exact ⟨(le_add_of_nonneg_right (mul_nonneg (optimism hf hη hC ht) (sqrt_nonneg _))).trans (scores star).1,
        fun i => (scores i).2⟩)
  exact H _ _ budget le_rfl

/-- thm:NIGregret, with the coefficient E[L²] and global T = MG+n.
B bounds κᵢ |m₀ᵢ-μᵢ| jointly, so its paper value is admissible. -/
theorem regret_bound (E : Model ι Ω P) (star : ι) (hbest : ∀ i, E.μ i ≤ E.μ star)
    (σ : NNReal) (B p a floor c : ℝ) (G h : ℕ)
    (hσ : ∀ i, E.σ i ≤ σ) (hp : ∀ i, priorMass E i ≤ p)
    (hbias : ∀ i, priorMass E i*|location E i-E.μ i| ≤ B)
    (adm : Admissible σ B p h a G floor c)
    (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h)
    (policy : Follows (P:=P) (indices E G floor c act) act plans) (n : ℕ) :
    regret P (fun i => E.μ star-E.μ i) act G n ≤
      (G+1+failureBudget (Fintype.card ι) G a)*(∑ i : ι, (E.μ star-E.μ i)) +
      coefficient E σ B h a G c floor*log ((Fintype.card ι*G+n:ℕ)+1:ℝ)*(∑ i, 1/(E.μ star-E.μ i)) := by
  exact (run_bound E star σ B p a floor c G h hσ hp hbias adm act plans policy).regret hbest adm.2.1 n
end
end Journal.NIG

namespace Journal.NIG
open MeasureTheory Real
noncomputable section
/-- thm:NIGregret, specializing p, B₀ and σmax to the paper's separate maxima.
The same numerical constants cover every calendar horizon and every exact
conditional-uniform execution. -/
theorem paper_regret {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
    {P : Measure Ω} [IsProbabilityMeasure P] (E : Model ι Ω P)
    (rank : ι ≃ Fin (Fintype.card ι)) (star : ι) (hbest : ∀ i, E.μ i ≤ E.μ star)
    (a f c : ℝ) (G N : ℕ) (_hN : 2 ≤ N)
    (ad : Admissible ((largest E.σ : NNReal) : ℝ) (largest (fun i => priorMass E i*|location E i-E.μ i|))
      (largest (priorMass E)) (N-1:ℕ) a G f c) :
    ∃ C₀ C₁ : ℝ, 0 < C₀ ∧ 0 < C₁ ∧ ∀ (act : ℕ → Ω → ι) (q : ℕ → Ω → Plan ι (N-1)),
      UniformRun E.reward G (indices E G f c act) act q P → ∀ T : ℕ,
      calendarRegret rank P (fun i => E.μ star-E.μ i) act G T ≤
        C₀*(∑ i : ι, (E.μ star-E.μ i))+C₁*log ((T:ℝ)+1)*(∑ i, 1/(E.μ star-E.μ i)) := by
  let σ := largest E.σ
  let B := largest (fun i => priorMass E i*|location E i-E.μ i|)
  let p := largest (priorMass E)
  let h := N-1
  let C₀ := (G:ℝ)+1+failureBudget (Fintype.card ι) G a
  let C₁ := coefficient E σ B h a G c f
  have budget := failureBudget_nonneg (Fintype.card ι) G a
  have hg : 0 < (G:ℝ) := Nat.cast_pos.mpr ad.2.1
  have σ0 : 0 < (σ:ℝ) := (E.σpos star).trans_le (le_largest E.σ star)
  have B0 : 0 ≤ B := (mul_nonneg (E.precision star).le (abs_nonneg (location E star-E.μ star))).trans
    (le_largest (fun i => priorMass E i*|location E i-E.μ i|) star)
  have a0 : 0 < a := by linarith [ad.1]
  have x0 : 0 < A σ B h a G := by unfold A D; positivity
  have e0 : 0 ≤ eta h G := by unfold eta; positivity
  have he : eta h G < 1 := (div_lt_one (by positivity)).mpr (by linarith [ad.2.2.1])
  have hf := ad.2.2.2.1
  have hc : 0 ≤ c := le_trans (div_nonneg (mul_nonneg x0.le (sqrt_nonneg _)) (mul_nonneg hf.le (sub_nonneg.mpr he.le))) ad.2.2.2.2
  have intL := coefficient_integrable (scale_envelope E f hf.le).2.1 (σ:ℝ) B a G c h
  have H := integral_mono (integrable_const ((A σ B h a G)^2)) intL (fun ω =>
    pow_le_pow_left₀ x0.le (le_add_of_nonneg_right (mul_nonneg (mul_nonneg hc (hf.le.trans (le_max_left f (rawScale E ω)))) (by linarith : 0 ≤ 1+eta h G))) 2)
  have hK : 0 < C₁ := (sq_pos_of_pos x0).trans_le (by simpa [C₁,coefficient,L] using H)
  refine ⟨C₀,C₁,by dsimp [C₀]; positivity,hK,?_⟩
  intro act q policy T
  apply calendar_bound rank _ (fun i => sub_nonneg.mpr (hbest i)) act G T C₀ C₁
    (by dsimp [C₀]; linarith) hK.le
  exact regret_bound E star hbest σ B p a f c G h (le_largest _) (le_largest _) (le_largest _) ad act q policy.follows
end
end Journal.NIG
