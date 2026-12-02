import Journal.Support.Concentration
import Journal.Support.Tuning

/-! Manuscript statement (lem:BB_conc).

\begin{lemma}[Uniform Beta-Bernoulli concentration]\label{lem:BB_conc}
    For each arm $i$, let
    \begin{equation}
        \hat{r}_{i,m} = \frac{1}{m}\sum_{j=1}^m X_i(j)
    \end{equation}
    represent the empirical mean of its first $m$ observations.
    Define the concentration event
    \begin{equation}
        \mathcal{G}_k = \bigcap_{i=1}^M\bigcap_{m=1}^k\left\{|\hat{r}_{i,m} - \mu_i|\leq\sqrt{\frac{a\log (k+1)}{m}}\right\}.
    \end{equation}
    Then
    \begin{equation}
        \mathbb{P}(\mathcal{G}_k^c) \leq 2Mk(k+1)^{-2a}.
    \end{equation}
    Additionally, on $\mathcal{G}_k$, the posterior means satisfy
    \begin{equation}
        |\mu_i(x(k)) - \mu_i| \leq D_B \sqrt{\frac{\log (k+1)}{N_i(k)}}.
    \end{equation}
\end{lemma}
-/

namespace Journal.BB
open MeasureTheory ProbabilityTheory Real Finset
variable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι]
variable {P : Measure Ω} [IsProbabilityMeasure P]

/-- lem:BB_conc. The theorem applies to all independent [0,1] reward stacks,
so in particular to the Bernoulli stacks of the paper. -/
theorem concentration (X : ι → ℕ → Ω → ℝ) (μ mass prior : ι → ℝ)
    (hm : ∀ i j, Measurable (X i j)) (hind : ∀ i, iIndepFun (X i) P)
    (hX : ∀ i j, ∀ᵐ ω ∂P, X i j ω ∈ Set.Icc (0:ℝ) 1)
    (hμ : ∀ i j, ∫ ω, X i j ω ∂P = μ i)
    (p a : ℝ) (ha : 1 < a) (G k : ℕ) (hG : 0 < G) (hk : 0 < k)
    (hp : ∀ i, 0 ≤ mass i) (hbias : ∀ i, mass i * |prior i - μ i| ≤ p) :
    let radius := fun m : ℕ => sqrt (a * log (k+1)/m)
    P.real (good X μ radius k)ᶜ ≤ 2*Fintype.card ι*k*(k+1 : ℝ)^(-(2*a)) ∧
    ∀ ω ∈ good X μ radius k, ∀ i (m : ℕ), G ≤ m → m ≤ k →
      |(mass i*prior i + m*average (X i) m ω)/(mass i+m) - μ i| ≤
        D p a G * sqrt (log (k+1)/m) := by
  dsimp only
  constructor
  · have H := prefix_union (P := P) X μ (1/4) (by norm_num) (2*a) (by linarith) k
      (fun i => (hind i).comp (fun _ x => x-μ i) (fun _ => measurable_id.sub_const _)) (by
        intro i j
        rw [← hμ i j]
        convert hasSubgaussianMGF_of_mem_Icc (hm i j).aemeasurable (hX i j) using 1; norm_num)
    convert H using 3; norm_num; ring_nf
  · intro ω hg i m hGm hmk
    have H := hg i m (mem_Icc.mpr ⟨hG.trans_le hGm, hmk⟩)
    apply posterior_confidence _ _ _ _ _ _ _ _ _ (hp i) (by exact_mod_cast hG)
      (by exact_mod_cast hGm) (log_le_log (by norm_num) (by exact_mod_cast (show 2 ≤ k+1 by omega)))
      (hbias i) (sqrt_nonneg _)
    rwa [← sqrt_mul (by linarith : 0 ≤ a), ← mul_div_assoc]
end Journal.BB
