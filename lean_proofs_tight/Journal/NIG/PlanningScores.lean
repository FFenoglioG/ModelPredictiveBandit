import Journal.Support.Indices
import Journal.NIG.Concentration

/-! Manuscript statement (lem:nig_scores).

\begin{lemma}[Normal-Inverse-Gamma planning score bounds]\label{lem:nig_scores}
Let $h = N-1$ and define
\begin{subequations}
    \begin{align}
        C &= 1+\frac{p}{G},\\
        A &= D\left(1+\frac{2h}{G}\right),\\
        \eta &= \frac{h}{2G},\\
        L &= A+cH(1+\eta),
    \end{align}
\end{subequations}
with the random coefficient $L$ satisfying $\mathbb{E}[L^2] < \infty$.
    Then, on $\mathcal{G}_k$, the marginal planning scores fulfill
    \begin{subequations}\label{eq:nig_bounds}
        \begin{align}
        W_{i^\star}(k)&\geq \mu^\star+\left[\frac{(1-\eta)c\underline{\sigma}}{\sqrt{C}}-A\right]\sqrt{\frac{\log(k+1)}{N_{i^\star}(k)}},\\
        W_i(k) &\leq \mu_i+L \sqrt{\frac{\log(k+1)}{N_i(k)}},
    \end{align}
    \end{subequations}
    given $\eta<1$.
\end{lemma}
-/

namespace Journal.NIG
open Real MeasureTheory
noncomputable section
variable {ι : Type*} [Fintype ι] {h : ℕ}

def snapshot (n p m r : ℝ) : IndexState := ⟨p+n,m,r,0⟩

/-- Finite second moment of the coefficient from the fourth-moment envelope. -/
theorem coefficient_integrable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsProbabilityMeasure P] {H : Ω → ℝ} (hH : MemLp H 4 P) (σ B a G c : ℝ) (h : ℕ) :
    Integrable (fun ω => (L σ B h a G c (H ω))^2) P := by
  have h2 : MemLp H 2 P := hH.mono_exponent (by norm_num)
  have hm := (memLp_const (μ := P) (p := 2) (A σ B h a G)).add
    ((h2.const_mul c).mul_const (1+eta h G))
  exact hm.integrable_sq

/-- lem:nig_scores. Z is held fixed inside the solve. The samplewise bound
applies at every history at which Z ≤ H and both confidence bounds hold. -/
theorem planning_scores (q : Plan ι h) (n mass m r μ : ι → ℝ) (p σ B a G l c floor Z H : ℝ)
    (hG : 0 < G) (hn : ∀ i, G ≤ n i) (hp : ∀ i, 0 ≤ mass i) (hcap : ∀ i, mass i ≤ p)
    (hc : 0 ≤ c) (hf : 0 < floor) (hfZ : floor ≤ Z) (hZH : Z ≤ H)
    (hl : 0 ≤ l) (hη : eta h G < 1)
    (hm : ∀ i, |m i-μ i| ≤ D σ B a G*sqrt (l/n i))
    (hr : ∀ i, |r i-μ i| ≤ D σ B a G*sqrt (l/n i)) (i : ι) :
    let W := marginal (fun j => index (snapshot (n j) (mass j) (m j) (r j)) (c*Z*sqrt l)) q i
    μ i + ((1-eta h G)*c*floor/sqrt (C p G) - A σ B h a G)*sqrt (l/n i) ≤ W ∧
    W ≤ μ i + L σ B h a G c H * sqrt (l/n i) := by
  let s := fun j => snapshot (n j) (mass j) (m j) (r j)
  let amp := c*Z*sqrt l
  have hn' (j) := hG.trans_le (hn j)
  have hk (j) : 0 < (s j).precision := add_pos_of_nonneg_of_pos (hp j) (hn' j)
  have hscale : 0 ≤ c*Z := mul_nonneg hc (hf.le.trans hfZ)
  have err := marginal_error q s amp hk (fun _ => le_rfl) (mul_nonneg hscale (sqrt_nonneg _)) i
  have p0 := (hp i).trans (hcap i)
  have hC : 0 < C p G := by unfold C; positivity
  have cap : mass i+n i ≤ C p G*n i := by
    unfold C
    have H' := mul_le_mul_of_nonneg_left (hn i) (div_nonneg p0 hG.le)
    have E : p/G*G = p := by field_simp
    linarith [hcap i]
  have hb := bonus_bounds (n i) (mass i+n i) 0 l (C p G) (c*Z) (hn' i) hl hscale hC
    (by linarith [hp i]) (by linarith)
  simp only [add_zero] at hb err
  let R := sqrt (l/n i)
  let b := amp/sqrt (mass i+n i)
  have hlo : c*floor/sqrt (C p G)*R ≤ b := by
    apply le_trans _ hb.1
    gcongr
  have hup : b ≤ c*H*R := hb.2.trans (by gcongr)
  have dh : |r i-m i| ≤ 2*(D σ B a G*R) := by
    have H1 := abs_sub_le (r i) (μ i) (m i)
    rw [abs_sub_comm (μ i)] at H1
    linarith [hm i,hr i]
  have md : |r i-m i|/(mass i+n i) ≤ 2*(D σ B a G*R)/G :=
    div_le_div₀ ((abs_nonneg _).trans dh) dh hG (by linarith [hp i,hn i])
  have b0 : 0 ≤ b := div_nonneg (mul_nonneg hscale (sqrt_nonneg _)) (sqrt_nonneg _)
  have bd : b/(2*(mass i+n i)) ≤ b/(2*G) :=
    div_le_div_of_nonneg_left b0 (by positivity) (by linarith [hp i,hn i])
  simp only [derivativeBound, bonus, s, snapshot, add_zero] at err
  change |marginal _ q i - (m i+b)| ≤ h * (|r i-m i|/(mass i+n i)+b/(2*(mass i+n i))) at err
  have H' := err.trans (mul_le_mul_of_nonneg_left (add_le_add md bd) (Nat.cast_nonneg (α:=ℝ) h))
  have lb := mul_le_mul_of_nonneg_left hlo (sub_nonneg.mpr hη.le)
  have e0 : 0 ≤ eta h G := by unfold eta; positivity
  have ub := mul_le_mul_of_nonneg_right hup (by linarith : 0 ≤ 1+eta h G)
  dsimp only
  change _ ≤ marginal (fun j => index (s j) amp) q i ∧ marginal (fun j => index (s j) amp) q i ≤ _
  have hmR : |m i-μ i| ≤ D σ B a G*R := hm i
  let W := marginal (fun j => index (s j) amp) q i
  change |W - (m i+b)| ≤ h * (2*(D σ B a G*R)/G+b/(2*G)) at H'
  change μ i + ((1-eta h G)*c*floor/sqrt (C p G)-A σ B h a G)*R ≤ W ∧
    W ≤ μ i + L σ B h a G c H * R
  simp only [L, A, eta] at lb ub ⊢
  constructor
  · linear_combination lb + (abs_le.mp H').1 + (abs_le.mp hmR).1
  · linear_combination ub + (abs_le.mp H').2 + (abs_le.mp hmR).2
end
end Journal.NIG
