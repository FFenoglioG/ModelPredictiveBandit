import Journal.Support.Counts

/-! Manuscript statement (lem:sub_count).

\begin{lemma}[Suboptimal arm counting]\label{lem:sub_count}
    Fix a suboptimal arm $i$ and a horizon $T\geq MG$. Let $(\mathcal{G}_k)_{k\geq MG+1}$ be events such that, whenever arm $i$ is selected on $\mathcal{G}_k$ for $k\leq T$, its count $N_i(k)$ is at most $u$, where $u$ is nonnegative, possibly random, and has finite expectation. Then
    \begin{equation}
        \mathbb{E}[N_i(T+1)]\leq G+1+\mathbb{E}[u]
            +\sum_{k=MG+1}^{T}\mathbb{P}\bigl(A(k)=i,\ \mathcal{G}_k^c\bigr).
    \end{equation}

    In particular, suppose that on $\mathcal{G}_k$ the marginal planning scores satisfy
    \begin{subequations}\label{eq:score_b}
        \begin{align}
            W_{i^\star}(k) &\geq \mu^\star,\\
            W_i(k) &\leq \mu_i+L_i\sqrt{\frac{\log(k+1)}{N_i(k)}},
        \end{align}
    \end{subequations}
    where $L_i\geq0$ is possibly random with $\mathbb{E}[L_i^2]<\infty$. The one may take $u=L_i^2\log (T+1)/\Delta_i^2$. If the failure probabilities are summable, then the first bound gives
    % If the failure probabilities are summable, then
    \begin{equation}
        \mathbb{E}[N_i(T+1)]\leq G+1
        +\sum_{k=MG+1}^{\infty}\mathbb{P}(\mathcal{G}_k^c)
        +\frac{\mathbb{E}[L_i^2]}{\Delta_i^2}\log(T+1).
    \end{equation}
\end{lemma}
-/

namespace Journal
open Finset MeasureTheory Real
variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- The finite-horizon form of lem:sub_count. Only failures on which
the arm is actually pulled enter the additive sum. -/
theorem suboptimal_counting_finite (G n : ℕ) (pull good : ℕ → Set Ω)
    (hp : ∀ t, MeasurableSet (pull t)) (hg : ∀ t, MeasurableSet (good t))
    (u : Ω → ℝ) (hu : Integrable u P) (h0 : ∀ᵐ ω ∂P, 0 ≤ u ω)
    (hcount : ∀ᵐ ω ∂P, ∀ t < n, ω ∈ pull t → ω ∈ good t →
      (G : ℝ)+rounds (fun s => ω ∈ pull s) t ≤ u ω) :
    (∫ ω, ((G:ℝ)+rounds (fun s => ω ∈ pull s) n) ∂P) ≤
      G+1+(∫ ω, u ω ∂P)+∑ t ∈ range n, P.real (pull t ∩ (good t)ᶜ) := by
  classical
  let fail (t : ℕ) := pull t ∩ (good t)ᶜ
  have hf (t) : MeasurableSet (fail t) := (hp t).inter (hg t).compl
  have path : ∀ᵐ ω ∂P, (G:ℝ)+rounds (fun s => ω ∈ pull s) n ≤
      ((G:ℝ)+1+u ω)+(rounds (fun t => ω ∈ fail t) n : ℝ) := by
    filter_upwards [h0,hcount] with ω nonneg H
    have split := rounds_split (fun t => ω ∈ pull t) (fun t => ω ∈ fail t) n
    have count := good_rounds_le (fun t => ω ∈ pull t) (fun t => ω ∉ fail t) G n (u ω) nonneg
      (fun t ht sel good' => H t ht sel (by by_contra ng; exact good' ⟨sel,ng⟩))
    have cast := Nat.cast_le (α:=ℝ) |>.mpr split
    push_cast at cast
    linarith
  have ib := rounds_integrable (P:=P) fail hf n
  have hh := integral_mono_ae ((integrable_const (G:ℝ)).add (rounds_integrable _ hp n))
    (((integrable_const _).add hu).add ib) path
  simp only [Pi.add_apply] at hh
  rw [integral_add (f:=fun ω => (G:ℝ)+1+u ω) ((integrable_const _).add hu) ib,integral_add (integrable_const _) hu,
    expected_rounds fail hf] at hh
  simpa using hh

/-- lem:sub_count. t counts optimization rounds after warm-up; the global
decision index is start+t+1 and the final calendar horizon is start+n.
best and chosen are the two marginal scores in eq:score_b. -/
theorem suboptimal_counting (G start n : ℕ) (hG : 0 < G)
    (pull bad : ℕ → Set Ω) (hp : ∀ t, MeasurableSet (pull t)) (hb : ∀ t, MeasurableSet (bad t))
    (μ μstar : ℝ) (hgap : μ < μstar) (L : Ω → ℝ)
    (hL : ∀ᵐ ω ∂P, 0 ≤ L ω) (hint : Integrable (fun ω => L ω ^ 2) P)
    (hs : Summable (fun t => P.real (bad t)))
    (best chosen : ℕ → Ω → ℝ)
    (hselect : ∀ᵐ ω ∂P, ∀ t < n, ω ∈ pull t → best t ω ≤ chosen t ω)
    (hgood : ∀ᵐ ω ∂P, ∀ t < n, ω ∉ bad t →
      μstar ≤ best t ω ∧ chosen t ω ≤ μ + L ω *
        sqrt (log ((start:ℝ)+t+2) / (G + rounds (fun s => ω ∈ pull s) t))) :
    (∫ ω, (G + rounds (fun t => ω ∈ pull t) n : ℝ) ∂P) ≤
      G+1+(∑' t, P.real (bad t)) +
        (∫ ω, L ω ^ 2 ∂P)*log ((start:ℝ)+n+1)/(μstar-μ)^2 := by
  classical
  let l := log ((start:ℝ)+n+1)
  let Δ := μstar-μ
  have hd : 0 < Δ := sub_pos.mpr hgap
  have hl : 0 ≤ l := log_nonneg (by linarith [Nat.cast_nonneg (α:=ℝ) start,Nat.cast_nonneg (α:=ℝ) n])
  have hc : ∀ᵐ ω ∂P, (G + rounds (fun t => ω ∈ pull t) n : ℝ) ≤
      (G+1 + rounds (fun t => ω ∈ bad t) n : ℝ) + L ω^2 * l / Δ^2 := by
    filter_upwards [hL, hselect, hgood] with ω hpos hsel hg
    have H := good_rounds_le (fun t => ω ∈ pull t) (fun t => ω ∉ bad t) G n
      (L ω^2*l/Δ^2) (by positivity) (by
        intro t ht hpt hbt
        let m : ℝ := G + rounds (fun s => ω ∈ pull s) t
        have hm : 0 < m := by dsimp [m]; positivity
        have hlog : 0 ≤ log ((start:ℝ)+t+2) := log_nonneg (by linarith [Nat.cast_nonneg (α:=ℝ) start,Nat.cast_nonneg (α:=ℝ) t])
        have hmono : log ((start:ℝ)+t+2) ≤ l := by
          apply log_le_log (by positivity)
          have : (t:ℝ)+1 ≤ n := by exact_mod_cast ht
          linarith
        have h : Δ ≤ L ω * sqrt (log ((start:ℝ)+t+2)/m) := by
          dsimp [Δ,m]; linarith [(hg t ht hbt).1, (hg t ht hbt).2, hsel t ht hpt]
        have hsq := pow_le_pow_left₀ hd.le h 2
        rw [mul_pow, sq_sqrt (div_nonneg hlog hm.le), ← mul_div_assoc, le_div_iff₀ hm] at hsq
        rw [le_div_iff₀ (sq_pos_of_pos hd)]
        change m*Δ^2 ≤ _
        rw [mul_comm m]
        exact hsq.trans (mul_le_mul_of_nonneg_left hmono (sq_nonneg _)))
    have hsplit : rounds (fun t => ω ∈ pull t) n ≤
        rounds (fun t => ω ∈ pull t ∧ ω ∉ bad t) n + rounds (fun t => ω ∈ bad t) n := by
      exact rounds_split (fun t => ω ∈ pull t) (fun t => ω ∈ bad t) n
    have splitR : (rounds (fun t => ω ∈ pull t) n : ℝ) ≤
        rounds (fun t => ω ∈ pull t ∧ ω ∉ bad t) n + rounds (fun t => ω ∈ bad t) n := by exact_mod_cast hsplit
    linarith
  have hi := integral_mono_ae ((integrable_const _).add (rounds_integrable pull hp n))
    (((integrable_const _).add (rounds_integrable bad hb n)).add ((hint.mul_const l).div_const (Δ^2))) hc
  have hiR : Integrable (fun ω => (G:ℝ)+1 + rounds (fun t => ω ∈ bad t) n) P :=
    (integrable_const _).add (rounds_integrable bad hb n)
  change (∫ ω, ((G:ℝ)+rounds (fun t => ω ∈ pull t) n) ∂P) ≤
    ∫ ω, ((G:ℝ)+1 + rounds (fun t => ω ∈ bad t) n) + L ω^2*l/Δ^2 ∂P at hi
  rw [integral_add hiR ((hint.mul_const l).div_const _),
      integral_add (integrable_const ((G:ℝ)+1)) (rounds_integrable bad hb n), expected_rounds bad hb,
      integral_div, integral_mul_const] at hi
  simp only [integral_const,probReal_univ,one_smul] at hi
  change _ ≤ (G:ℝ)+1+ _ + _ * l / Δ^2
  linarith [hs.sum_le_tsum (range n) (fun _ _ => measureReal_nonneg)]
end Journal
