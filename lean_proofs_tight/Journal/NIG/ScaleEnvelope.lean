import Journal.Support.GaussianPrefixes
import Journal.Support.History
import Journal.Common.PredictiveState

/-! Manuscript statement (lem:env).

\begin{lemma}[Gaussian scale envelope]\label{lem:env}
    Let $\hat{\sigma}_{i,m}$ be the NIG posterior estimate of the observation standard deviation after the first $m$ rewards of arm $i$. Define
    \begin{equation}
        H = \max \{\underline{\sigma}, \max_{i \in \mathcal{A}} \sup_{m \geq 1} \hat{\sigma}_{i,m}\}.
    \end{equation}
    Then $H$ is measurable and satisfies $\underline{\sigma} \leq Z(k) \leq H$ and $\mathbb{E}[H^4] < \infty$.
\end{lemma}
-/

namespace Journal.NIG
open Real MeasureTheory ProbabilityTheory Finset
noncomputable section
variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

structure Model (ι Ω : Type*) [MeasurableSpace Ω] (P : Measure Ω) where
  noise : ι → ℕ → Ω → ℝ
  μ : ι → ℝ
  σ : ι → NNReal
  prior : ι → GaussianState
  σpos : ∀ i, 0 < σ i
  precision : ∀ i, 0 < (prior i).κ
  shape : ∀ i, 1 < (prior i).α
  rate : ∀ i, 0 < (prior i).β
  measurable : ∀ i j, Measurable (noise i j)
  independent : ∀ i, iIndepFun (noise i) P
  law : ∀ i j, P.map (noise i j) = gaussianReal 0 1

def Model.reward (E : Model ι Ω P) (i : ι) (j : ℕ) (ω : Ω) :=
  E.μ i + E.σ i * E.noise i j ω

/-- Sufficient-statistic expression for the posterior rate, centered at the
prior location. The correction subtracts the fitted posterior displacement. -/
def posteriorRate (s : GaussianState) (x : ℕ → ℝ) (n : ℕ) :=
  s.β + ((∑ j ∈ range n, (x j-s.m)^2) -
    (∑ j ∈ range n, (x j-s.m))^2/(s.κ+n))/2

/-- The sufficient-statistic rate agrees with the usual sum of squared
residuals about the empirical mean plus the prior correction. -/
theorem posteriorRate_formula (s : GaussianState) (x : ℕ → ℝ) (n : ℕ)
    (hk : 0 < s.κ) (hn : 0 < n) :
    let r := (∑ j ∈ range n, x j)/(n:ℝ)
    posteriorRate s x n = s.β + (∑ j ∈ range n, (x j-r)^2)/2 +
      s.κ*n/(2*(s.κ+n))*(r-s.m)^2 := by
  dsimp only
  have hn' : 0 < (n:ℝ) := by exact_mod_cast hn
  have id (a : ℝ) : ∑ j ∈ range n, (x j-a)^2 =
      (∑ j ∈ range n, (x j)^2) - 2*a*(∑ j ∈ range n, x j) + n*a^2 := by
    simp_rw [sub_sq,show ∀ j, 2*x j*a = 2*a*x j by intro j;ring]
    simp [sum_add_distrib,sum_sub_distrib,mul_sum]
  simp only [posteriorRate,id,sum_sub_distrib,sum_const,card_range,nsmul_eq_mul]
  field_simp [hn'.ne', (add_pos hk hn').ne']
  ring

def estimatedScale (E : Model ι Ω P) (i : ι) (n : ℕ) (ω : Ω) :=
  sqrt (posteriorRate (E.prior i) (fun j => E.reward i j ω) n / ((E.prior i).α+n/2-1))

def rawScale (E : Model ι Ω P) (ω : Ω) := ⨆ j : ι × ℕ, estimatedScale E j.1 (j.2+1) ω

def envelope (E : Model ι Ω P) (floor : ℝ) (ω : Ω) := max floor (rawScale E ω)

omit [Nonempty ι] [IsProbabilityMeasure P] in
lemma raw_measurable (E : Model ι Ω P) : Measurable (rawScale E) := by
  apply Measurable.iSup
  intro j
  unfold estimatedScale posteriorRate Model.reward
  have := E.measurable
  fun_prop

/-- lem:env. The upper bound holds simultaneously for every positive prefix
and every arm almost surely, hence also for the history-selected leader. -/
theorem scale_envelope (E : Model ι Ω P) (floor : ℝ) (hf : 0 ≤ floor) :
    Measurable (envelope E floor) ∧ MemLp (envelope E floor) 4 P ∧
    ∀ᵐ ω ∂P, ∀ i n, 0 < n → floor ≤ max floor (estimatedScale E i n ω) ∧
        max floor (estimatedScale E i n ω) ≤ envelope E floor ω := by
  classical
  choose V mV Vpos intV prefixBound tailBound using
    fun i => prefix_envelope (E.noise i) (E.measurable i) (E.independent i) (E.law i)
  let A (i : ι) := 2*(E.prior i).β + 2*(E.μ i-(E.prior i).m)^2
  let B (i : ι) := 2*(E.σ i : ℝ)^2
  have a0 (i) : 0 ≤ A i := by dsimp [A]; have := E.rate i; positivity
  have b0 (i) : 0 ≤ B i := by dsimp [B]; positivity
  have upper : ∀ᵐ ω ∂P, ∀ i n, estimatedScale E i (n+1) ω ≤ sqrt (A i+B i*V i ω) := by
    filter_upwards [ae_all_iff.mpr prefixBound] with ω H
    intro i n
    apply sqrt_le_sqrt
    have hk := E.precision i
    have hα := E.shape i
    have hβ := E.rate i
    let m : ℝ := n+1
    have hm : 1 ≤ m := by dsimp [m]; linarith [Nat.cast_nonneg (α:=ℝ) n]
    have hm' : 0 < m := by linarith
    have den : 0 < (E.prior i).α+m/2-1 := by linarith
    have ss : ∑ j ∈ range (n+1), (E.reward i j ω - (E.prior i).m)^2 ≤
        m* (2*(E.μ i-(E.prior i).m)^2) + 2*(E.σ i:ℝ)^2 * ∑ j ∈ range (n+1), (E.noise i j ω)^2 := by
      calc
        _ ≤ ∑ j ∈ range (n+1), (2*(E.μ i-(E.prior i).m)^2 + 2*(E.σ i:ℝ)^2*(E.noise i j ω)^2) := by
          apply sum_le_sum
          intro j _
          unfold Model.reward
          nlinarith [sq_nonneg ((E.μ i-(E.prior i).m) - E.σ i*E.noise i j ω)]
        _ = _ := by simp [sum_add_distrib,←mul_sum,m]
    have T := (div_le_iff₀ hm').mp (H i n)
    have T' := mul_le_mul_of_nonneg_left T (b0 i)
    have q0 : 0 ≤ (∑ j ∈ range (n+1), (E.reward i j ω - (E.prior i).m))^2 / ((E.prior i).κ+m) := by positivity
    have maj := mul_nonneg (add_nonneg (a0 i) (mul_nonneg (b0 i) (Vpos i ω))) (sub_nonneg.mpr hα.le)
    simp only [posteriorRate,Nat.cast_succ]
    apply (div_le_iff₀ den).mpr
    change _ ≤ (A i+B i*V i ω)*((E.prior i).α+m/2-1)
    dsimp only [A,B] at maj T' ⊢
    change (∑ j ∈ range (n+1), (E.noise i j ω)^2) ≤ V i ω*m at T
    change (E.prior i).β + ((∑ j ∈ range (n+1), (E.reward i j ω - (E.prior i).m)^2) -
      (∑ j ∈ range (n+1), (E.reward i j ω - (E.prior i).m))^2/((E.prior i).κ+m))/2 ≤ _
    nlinarith [mul_nonneg (sub_nonneg.mpr hm) hβ.le]
  have meas : Measurable (envelope E floor) := measurable_const.max (raw_measurable E)
  let U (ω : Ω) := floor^4 + ∑ i, (2*(A i)^2 + 2*(B i)^2*(V i ω)^2)
  have intU : Integrable U P := (integrable_const _).add (integrable_finset_sum _ (fun i _ =>
    (integrable_const _).add ((intV i).const_mul _)))
  have dom : ∀ᵐ ω ∂P, BddAbove (Set.range (fun j : ι × ℕ => estimatedScale E j.1 (j.2+1) ω)) ∧
      (envelope E floor ω)^4 ≤ U ω := by
    filter_upwards [upper] with ω H
    obtain ⟨i,_,best⟩ := exists_max_image univ (fun j => sqrt (A j+B j*V j ω)) univ_nonempty
    have ub (v : ι × ℕ) := (H v.1 v.2).trans (best v.1 (mem_univ _))
    refine ⟨⟨_,by rintro _ ⟨v,rfl⟩;exact ub v⟩,?_⟩
    have cap : envelope E floor ω ≤ max floor (sqrt (A i+B i*V i ω)) := max_le_max_left _ (ciSup_le ub)
    have nonneg (j : ι) : 0 ≤ 2*(A j)^2+2*(B j)^2*(V j ω)^2 := by positivity
    have su := single_le_sum (s:=univ) (fun j _ => nonneg j) (mem_univ i)
    have four := pow_le_pow_left₀ (hf.trans (le_max_left _ _)) cap 4
    apply four.trans
    dsimp [U]
    rcases le_total floor (sqrt (A i+B i*V i ω)) with h|h
    · rw [max_eq_right h,show (4:ℕ)=2*2 by decide,pow_mul,sq_sqrt (add_nonneg (a0 i) (mul_nonneg (b0 i) (Vpos i ω)))]
      apply le_trans _ (su.trans (le_add_of_nonneg_left (pow_nonneg hf _)))
      nlinarith only [sq_nonneg (A i-B i*V i ω)]
    · rw [max_eq_left h]
      linarith [sum_nonneg (s:=univ) (fun j _ => nonneg j)]
  have lp : MemLp (envelope E floor) 4 P := by
    apply (integrable_norm_rpow_iff meas.aestronglyMeasurable (by norm_num : (4:ENNReal) ≠ 0) (by norm_num)).mp
    have hpos (ω : Ω) : 0 ≤ envelope E floor ω := hf.trans (le_max_left _ _)
    have ii : Integrable (fun ω => (envelope E floor ω)^4) P := by
      apply intU.mono' (meas.pow_const 4).aestronglyMeasurable
      filter_upwards [dom] with ω H
      simpa only [Real.norm_eq_abs,abs_of_nonneg (pow_nonneg (hpos ω) 4)] using H.2
    simpa [Real.norm_eq_abs,abs_of_nonneg (hpos _)] using ii
  refine ⟨meas,lp,?_⟩
  filter_upwards [dom] with ω H
  intro i n hn
  obtain ⟨k,rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
  exact ⟨le_max_left _ _,max_le_max_left _ (le_ciSup H.1 (i,k))⟩
end
end Journal.NIG
