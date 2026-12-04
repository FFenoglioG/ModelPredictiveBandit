import Journal.NIG.Regret
import Journal.Support.ScaleLimits

/-! Manuscript statement (cor:nig_num_c).

\begin{corollary}[Infimum of the NIG leading regret-bound coefficient]
\label{cor:nig_num_c}
Fix a Gaussian bandit instance, admissible NIG prior parameters, and a finite prediction horizon $N\geq2$. Over all choices of $(a,G,c,\underline{\sigma})$ satisfying the sufficient conditions of \autoref{thm:NIGregret}, the infimum of the leading regret-bound coefficient $C_{1,G}=\mathbb E[L^2]$ is $16\sigma_{\max}^2$, and it is not attained.
Consequently, for every $\epsilon>0$, finite parameters
$(a,G,c,\underline{\sigma})$ can be chosen independently of $T$ such that
\begin{equation}
    R_T
    \leq C_{0,G}(\epsilon)\sum_{i:\Delta_i>0}\Delta_i
      +(16\sigma_{\max}^2+\epsilon)\log(T+1)
         \sum_{i:\Delta_i>0}\frac{1}{\Delta_i},
    \qquad T\geq MG.
    \label{eq:NIG_numerical_regret_bound}
\end{equation}
Here, $C_{0,G}(\epsilon)$ is finite and independent of $T$, but may
depend on $\epsilon$. The bandit instance, priors,
and prediction horizon remain fixed throughout.
\end{corollary}
-/

namespace Journal.NIG
open MeasureTheory Real Filter Topology
noncomputable section
variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

/-- cor:nig_num_c, strict lower bound and ε characterization of the infimum. -/
theorem coefficient_infimum (E : Model ι Ω P) (σ B p : ℝ) (h : ℕ)
    (hσ : 0 < σ) (hB : 0 ≤ B) (hp : 0 ≤ p) :
    (∀ a G f c, Admissible σ B p h a G f c → 16*σ^2 < coefficient E σ B h a G c f) ∧
    ∀ ε : ℝ, 0 < ε → ∃ a G f c, Admissible σ B p h a G f c ∧
      coefficient E σ B h a G c f < 16*σ^2+ε := by
  constructor
  · intro a G f c adm
    obtain ⟨ha,hG,hg,hf,ht⟩ := adm
    have hg' : 0 < (G:ℝ) := by exact_mod_cast hG
    let x := A σ B h a G
    have hx : 0 ≤ x := by dsimp [x,A,D]; positivity
    have hC : 1 ≤ sqrt (C p G) := by
      have : 1 ≤ C p G := by unfold C; linarith [div_nonneg hp hg'.le]
      simpa using sqrt_le_sqrt this
    have hη : eta h G < 1 := (div_lt_one (by positivity)).mpr (by linarith)
    have hη0 : 0 ≤ eta h G := by unfold eta; positivity
    have hc : 0 ≤ c := le_trans (div_nonneg (mul_nonneg hx (sqrt_nonneg _))
      (mul_nonneg hf.le (sub_nonneg.mpr hη.le))) ht
    have prod : x ≤ c*f := by
      have H := (div_le_iff₀ (mul_pos hf (sub_pos.mpr hη))).mp ht
      change x*sqrt (C p G) ≤ _ at H
      linarith [mul_le_mul_of_nonneg_left hC hx,mul_nonneg (mul_nonneg hc hf.le) hη0]
    have low (ω) : 2*x ≤ L σ B h a G c (envelope E f ω) := by
      have H := mul_le_mul_of_nonneg_left (le_max_left f (rawScale E ω)) hc
      have H' := mul_nonneg (mul_nonneg hc (hf.le.trans (le_max_left f (rawScale E ω)))) hη0
      change 2*x ≤ x+c*max f (rawScale E ω)*(1+eta h G)
      linarith
    have hi := coefficient_integrable (scale_envelope E f hf.le).2.1 σ B a G c h
    have lb := integral_mono (integrable_const ((2*x)^2)) hi
      (fun ω => pow_le_pow_left₀ (by positivity) (low ω) 2)
    simp only [integral_const,probReal_univ,one_smul] at lb
    have D0 : sqrt (2*a)*σ ≤ D σ B a G := by unfold D; linarith [div_nonneg hB (sqrt_nonneg ((G:ℝ)*log 2))]
    have X : sqrt (2*a)*σ ≤ x := by
      apply D0.trans
      change _ ≤ D σ B a G*(1+2*h/G)
      have := mul_nonneg ((by positivity : 0 ≤ sqrt (2*a)*σ).trans D0)
        (by positivity : 0 ≤ 2*(h:ℝ)/G)
      linarith
    have sq := pow_le_pow_left₀ (by positivity : 0 ≤ sqrt (2*a)*σ) X 2
    rw [mul_pow,sq_sqrt (by linarith)] at sq
    apply lt_of_lt_of_le _ lb
    nlinarith [mul_pos (sub_pos.mpr ha) (sq_pos_of_pos hσ)]
  · intro ε hε
    let a := 2+ε/(16*σ^2)
    have ha : 2 < a := by dsimp [a]; linarith [div_pos hε (by positivity : 0 < 16*σ^2)]
    have ltTarget : 8*a*σ^2 < 16*σ^2+ε := by
      dsimp [a]
      field_simp
      nlinarith [mul_pos hε (sq_pos_of_pos hσ)]
    have seq := warmup_limit σ B p h a (by linarith)
    obtain ⟨G,large,feas⟩ := ((seq.eventually (gt_mem_nhds ltTarget)).and (eventually_gt_atTop h)).exists
    have hG : 0 < G := by omega
    have hg' : 0 < (G:ℝ) := by exact_mod_cast hG
    have hg : (h:ℝ)/2 < G := by
      have H : (h:ℝ) < G := by exact_mod_cast feas
      linarith
    let x := A σ B h a G
    let e := eta h G
    let d := x*sqrt (C p G)/(1-e)
    have he : e < 1 := (div_lt_one (by positivity)).mpr (by linarith)
    have x0 : 0 ≤ x := by dsimp [x,A,D]; positivity
    have d0 : 0 ≤ d := div_nonneg (mul_nonneg x0 (sqrt_nonneg _)) (sub_nonneg.mpr he.le)
    let U := envelope E 0
    obtain ⟨mU,U4,_⟩ := scale_envelope E 0 le_rfl
    have lim := floor_limit (P:=P) U mU (fun _ => le_max_left _ _) (U4.mono_exponent (by norm_num))
      x (d*(1+e)) x0 (mul_nonneg d0 (by dsimp [e,eta]; positivity))
    obtain ⟨n,small⟩ := (lim.eventually (gt_mem_nhds large)).exists
    let f := (n:ℝ)+1
    have hf : 0 < f := by dsimp [f]; positivity
    refine ⟨a,G,f,threshold σ B p h a G f,⟨ha,hG,hg,hf,le_rfl⟩,?_⟩
    apply lt_of_eq_of_lt _ small
    apply integral_congr_ae
    apply ae_of_all
    intro ω
    have eqH : max 1 (U ω/f) = envelope E f ω/f := by
      rw [← div_self hf.ne', max_div_div_right hf.le]
      dsimp [U,envelope]
      rw [←max_assoc,max_eq_left hf.le]
    change (x + (x*sqrt (C p G)/(f*(1-e)))*envelope E f ω*(1+e))^2 =
      (x + d*(1+e)*max 1 (U ω/f))^2
    rw [eqH]
    dsimp [d]
    field_simp [hf.ne', (sub_pos.mpr he).ne']
end
end Journal.NIG

namespace Journal.NIG
open MeasureTheory Real
/-- eq:NIG_numerical_regret_bound. The quantified constants and parameters
precede the horizon and the choice of trajectory. Set σ to the largest
arm standard deviation for the coefficient in the paper. -/
theorem numerical_regret {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
    {P : Measure Ω} [IsProbabilityMeasure P] (E : Model ι Ω P) (σ : NNReal)
    (B p : ℝ) (h : ℕ) (hσ : ∀ i, E.σ i ≤ σ) (hp : ∀ i, priorMass E i ≤ p)
    (hbias : ∀ i, priorMass E i*|location E i-E.μ i| ≤ B) (ε : ℝ) (hε : 0 < ε) :
    ∃ a G f c C₀, Admissible σ B p h a G f c ∧ 0 < C₀ ∧ ∀ star, (∀ i, E.μ i ≤ E.μ star) →
    ∀ (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h), Follows (P:=P) (indices E G f c act) act plans → ∀ n : ℕ,
      regret P (fun i => E.μ star-E.μ i) act G n ≤ C₀*(∑ i : ι, (E.μ star-E.μ i)) +
        (16*(σ:ℝ)^2+ε)*log ((Fintype.card ι*G+n:ℕ)+1:ℝ)*(∑ i, 1/(E.μ star-E.μ i)) := by
  classical
  let i := Classical.arbitrary ι
  have B0 := (mul_nonneg (E.precision i).le (abs_nonneg _)).trans (hbias i)
  have σ0 : 0 < (σ:ℝ) := (E.σpos i).trans_le (hσ i)
  obtain ⟨a,G,f,c,ad,small⟩ := (coefficient_infimum E σ B p h σ0 B0 ((E.precision i).le.trans (hp i))).2 ε hε
  refine ⟨a,G,f,c,(G:ℝ)+1+failureBudget (Fintype.card ι) G a,ad,?_,?_⟩
  · have hs := failureBudget_nonneg (Fintype.card ι) G a
    positivity
  · intro star hbest act plans policy n
    apply (regret_bound E star hbest σ B p a f c G h hσ hp hbias ad act plans policy n).trans
    have H : 0 ≤ ∑ i, 1/(E.μ star-E.μ i) := Finset.sum_nonneg fun i _ => one_div_nonneg.mpr (sub_nonneg.mpr (hbest i))
    gcongr
    exact log_nonneg (by norm_num; positivity)
end Journal.NIG
