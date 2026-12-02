import Journal.Support.Indices
import Journal.BB.Concentration

/-! Manuscript statement (lem:BB_scores).

\begin{lemma}[Beta-Bernoulli planning score bounds]\label{lem:BB_scores}
    Let $h=N-1$ and define
    \begin{subequations}
        \begin{align}
            C_B &= 1 + \frac{p_{\max} +1}{G},\\
            A_B &= \frac{h}{\sqrt{G \log 2}} + \frac{c_vh}{2G},\\
            K_B &= D_B +c_v + A_B.
        \end{align}
    \end{subequations}
    Then, on $\mathcal{G}_k$, the marginal planning scores satisfy
    \begin{subequations}
        \begin{align}
            W_{i^\star}(k) &\geq \mu^\star + (c_vC_B^{-1/2} - D_B - A_B) \sqrt{\frac{\log(k+1)}{N_{i^\star}(k)}},\\
            W_i(k) &\leq \mu_i + K_B \sqrt{\frac{\log(k+1)}{N_i(k)}}.
        \end{align}
    \end{subequations}
\end{lemma}
-/

namespace Journal.BB
open Real
noncomputable section
variable {ι : Type*} [Fintype ι] {h : ℕ}

def snapshot (n p m r : ℝ) : IndexState := ⟨p+n,m,r,1⟩

/-- lem:BB_scores. The simultaneous confidence estimate supplies hconf at
the current history. Both inequalities hold for each arm. -/
theorem planning_scores (q : Plan ι h) (n mass m r μ : ι → ℝ) (p a G l c : ℝ)
    (hG : 0 < G) (hn : ∀ i, G ≤ n i) (hp : ∀ i, 0 ≤ mass i)
    (hcap : ∀ i, mass i ≤ p) (hc : 0 ≤ c) (hl : log 2 ≤ l)
    (hm : ∀ i, m i ∈ Set.Icc (0:ℝ) 1) (hr : ∀ i, r i ∈ Set.Icc (0:ℝ) 1)
    (hconf : ∀ i, |m i - μ i| ≤ D p a G * sqrt (l/n i)) (i : ι) :
    let W := marginal (fun j => index (snapshot (n j) (mass j) (m j) (r j)) (c*sqrt l)) q i
    μ i + (c/sqrt (C p G) - D p a G - A h G c)*sqrt (l/n i) ≤ W ∧
    W ≤ μ i + K p h a G c * sqrt (l/n i) := by
  let s := fun j => snapshot (n j) (mass j) (m j) (r j)
  let amp := c*sqrt l
  have hn' (j) := hG.trans_le (hn j)
  have hk (j) : 0 < (s j).precision := add_pos_of_nonneg_of_pos (hp j) (hn' j)
  have err := marginal_error q s amp hk (fun _ => by exact zero_le_one) (mul_nonneg hc (sqrt_nonneg _)) i
  have hl' : 0 < l := (log_pos (by norm_num : (1:ℝ)<2)).trans_le hl
  have p0 := (hp i).trans (hcap i)
  have hC : 0 < C p G := by unfold C; positivity
  have cap : mass i+n i+1 ≤ C p G*n i := by
    unfold C
    have H := mul_le_mul_of_nonneg_left (hn i) (div_nonneg (by linarith : 0 ≤ p+1) hG.le)
    have E : (p+1)/G*G = p+1 := by field_simp
    linarith [hcap i]
  obtain ⟨lo,up⟩ := bonus_bounds (n i) (mass i+n i) 1 l (C p G) c (hn' i) hl'.le hc hC (by linarith [hp i]) cap
  have rad : 1/n i ≤ 1/sqrt (G*log 2)*sqrt (l/n i) := by
    have H := mul_le_mul (hn i) hl (log_nonneg (by norm_num : (1:ℝ)≤2)) (hn' i).le
    have E : n i * sqrt (l/n i) = sqrt (n i*l) := by
      nth_rw 1 [← sqrt_sq (hn' i).le]
      rw [← sqrt_mul (sq_nonneg _)]
      congr 1; field_simp
    have HH := sqrt_le_sqrt H
    rw [← E] at HH
    rw [div_le_iff₀ (hn' i), one_div_mul_eq_div, div_mul_eq_mul_div, le_div_iff₀ (sqrt_pos.2 (mul_pos hG (log_pos (by norm_num))))]
    linarith
  have dist : |r i-m i| ≤ 1 := abs_le.mpr ⟨by linarith [(hr i).1,(hm i).2], by linarith [(hr i).2,(hm i).1]⟩
  have meanBound : |r i-m i|/(mass i+n i) ≤ 1/n i :=
    div_le_div₀ (by norm_num) dist (hn' i) (by linarith [hp i])
  have bonusBound : (amp/sqrt (mass i+n i+1))/(2*(mass i+n i+1)) ≤ c*sqrt (l/n i)/(2*G) :=
    div_le_div₀ (by positivity) up (by positivity) (by linarith [hp i, hn i])
  have H := mul_le_mul_of_nonneg_left (add_le_add (meanBound.trans rad) bonusBound) (Nat.cast_nonneg (α:=ℝ) h)
  change |marginal _ q i - (m i + amp/sqrt (mass i+n i+1))| ≤
    h*(|r i-m i|/(mass i+n i)+(amp/sqrt (mass i+n i+1))/(2*(mass i+n i+1))) at err
  have bound : |marginal (fun j => index (s j) amp) q i - (m i + amp/sqrt (mass i+n i+1))| ≤
      A h G c * sqrt (l/n i) := by apply err.trans; apply H.trans_eq; unfold A; ring
  dsimp only
  change _ ≤ marginal (fun j => index (s j) amp) q i ∧ marginal (fun j => index (s j) amp) q i ≤ _
  dsimp [amp] at bound
  unfold K
  constructor <;> nlinarith [(abs_le.mp bound).1,(abs_le.mp bound).2,(abs_le.mp (hconf i)).1,(abs_le.mp (hconf i)).2]
end
end Journal.BB
