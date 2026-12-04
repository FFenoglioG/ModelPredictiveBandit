import Journal.Support.Concentration
import Journal.Support.Tuning

/-! Manuscript statement (lem:nig_conc).

\begin{lemma}[Uniform Gaussian concentration]\label{lem:nig_conc}
    For each arm $i$, let the empirical mean of the first $m$ observations be
    \begin{equation}
        \hat{r}_{i,m} = \frac{1}{m}\sum_{j=1}^m X_i(j).
    \end{equation}
    Define the concentration event
    \begin{equation}
        \mathcal{G}_k = \bigcap_{i=1}^M\bigcap_{m=1}^k\left\{|\hat{r}_{i,m} - \mu_i|\leq \sigma_{\max} \sqrt{\frac{2a\log (k+1)}{m}}\right\}.
    \end{equation}
    Then
    \begin{equation}
        \mathbb{P}(\mathcal{G}_k^c) \leq 2Mk(k+1)^{-a}.
    \end{equation}
    Moreover, on $\mathcal{G}_k$, the empirical and posterior means satisfy
    \begin{subequations}
    \begin{align}
        |\hat{r}_i(k) - \mu_i | \leq D \sqrt{\frac{\log(k+1)}{N_i(k)}},\\
        |m_i(k) - \mu_i| \leq D \sqrt{\frac{\log(k+1)}{N_i(k)}}.
    \end{align}
    \end{subequations}
\end{lemma}
-/

namespace Journal.NIG
open MeasureTheory ProbabilityTheory Real Finset
variable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι]
variable {P : Measure Ω} [IsProbabilityMeasure P]

/-- lem:nig_conc. The law below is the centered Gaussian reward law for each arm.
B bounds the product of prior precision and its mean error, arm by arm. -/
theorem concentration (X : ι → ℕ → Ω → ℝ) (μ mass prior : ι → ℝ) (var : ι → NNReal)
    (hm : ∀ i j, Measurable (X i j)) (hind : ∀ i, iIndepFun (X i) P)
    (hlaw : ∀ i j, P.map (fun ω => X i j ω - μ i) = gaussianReal 0 (var i))
    (σ : NNReal) (hσ : 0 < σ) (hvar : ∀ i, var i ≤ σ^2)
    (B a : ℝ) (ha : 2 < a) (G k : ℕ) (hG : 0 < G) (hk : 0 < k)
    (hp : ∀ i, 0 ≤ mass i) (hbias : ∀ i, mass i * |prior i - μ i| ≤ B) :
    let radius := fun m : ℕ => (σ : ℝ)*sqrt (2*a * log (k+1)/m)
    P.real (good X μ radius k)ᶜ ≤ 2*Fintype.card ι*k*(k+1 : ℝ)^(-a) ∧
    ∀ ω ∈ good X μ radius k, ∀ i (m : ℕ), G ≤ m → m ≤ k →
      |average (X i) m ω - μ i| ≤ D σ B a G * sqrt (log (k+1)/m) ∧
      |(mass i*prior i + m*average (X i) m ω)/(mass i+m) - μ i| ≤
        D σ B a G * sqrt (log (k+1)/m) := by
  dsimp only
  constructor
  · have H := prefix_union (P := P) X μ (σ^2) (pow_pos hσ _) a (by linarith) k
      (fun i => (hind i).comp (fun _ x => x-μ i) (fun _ => measurable_id.sub_const _)) (by
        intro i j
        apply (HasSubgaussianMGF.id_map_iff ((hm i j).sub_const _).aemeasurable).mp
        rw [hlaw]
        constructor
        · exact fun t => integrable_exp_mul_gaussianReal t
        · intro t
          rw [mgf_gaussianReal (μ := 0) (v := var i) (by simp)]
          simp only [zero_mul, zero_add]
          apply exp_le_exp.mpr
          gcongr
          exact_mod_cast hvar i)
    have eqR (m : ℕ) : sqrt (2*(↑(σ^2) : ℝ)*a*log (k+1)/m) =
        (σ : ℝ)*sqrt (2*a*log (k+1)/m) := by
      rw [NNReal.coe_pow, show 2*(σ:ℝ)^2*a*log (k+1)/m =
        (σ:ℝ)^2*(2*a*log (k+1)/m) by ring, sqrt_mul (sq_nonneg _), sqrt_sq σ.coe_nonneg]
    simpa only [eqR] using H
  · intro ω hg i m hGm hmk
    have H := hg i m (mem_Icc.mpr ⟨hG.trans_le hGm, hmk⟩)
    have he : |average (X i) m ω - μ i| ≤ (sqrt (2*a)*σ)*sqrt (log (k+1)/m) := by
      calc
        _ ≤ _ := H
        _ = _ := by
          change (σ:ℝ)*sqrt (2*a*log (k+1)/m) = _
          rw [mul_div_assoc, sqrt_mul (by linarith : 0 ≤ 2*a)]
          ring
    have hB : 0 ≤ B := (mul_nonneg (hp i) (abs_nonneg _)).trans (hbias i)
    refine ⟨he.trans (mul_le_mul_of_nonneg_right (by unfold D; linarith [div_nonneg hB (sqrt_nonneg ((G:ℝ)*log 2))]) (sqrt_nonneg _)), ?_⟩
    exact posterior_confidence _ _ _ _ _ _ _ _ _ (hp i) (by exact_mod_cast hG)
      (by exact_mod_cast hGm) (log_le_log (by norm_num) (by exact_mod_cast (show 2 ≤ k+1 by omega)))
      (hbias i) (by positivity) he
end Journal.NIG
