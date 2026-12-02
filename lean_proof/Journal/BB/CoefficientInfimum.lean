import Journal.BB.Regret

/-! Manuscript statement (cor:bb_num_c).

\begin{corollary}[Infimum of the BB leading regret-bound coefficient]
\label{cor:bb_num_c}
Fix the number of arms $M\geq2$, prior parameters
$\alpha_i(1),\beta_i(1)>0$, and a finite prediction horizon
$N\geq2$. Let $p_{\max}=\max_i\{\alpha_i(1)+\beta_i(1)\}$ and $h=N-1.$
For parameters $(a,G,c_v)$ satisfying the sufficient conditions
of \autoref{thm:BBregret}, define $K_B =\sqrt a+\frac{p_{\max}+h}{\sqrt{G\log2}} +\left(1+\frac{h}{2G}\right)c_v.$
The infimum of the leading regret-bound coefficient $K_B^2$
over these admissible parameter choices is $4$, and it is
not attained.
Consequently, for every $\epsilon>0$, finite parameters
$(a,G,c_v)$ can be chosen independently of $T$ such that
\begin{equation}
    R_T
    \leq C_{0,B}(\epsilon)
         \sum_{i:\Delta_i>0}\Delta_i
      +(4+\epsilon)\log(T+1)
         \sum_{i:\Delta_i>0}\frac{1}{\Delta_i},
    \qquad T\geq MG,
    \label{eq:BB_numerical_regret_bound}
\end{equation}
where $C_{0,B}(\epsilon)$ is finite and independent of $T$.
The priors and prediction horizon remain fixed throughout.
\end{corollary}
-/

namespace Journal.BB
open Real Filter Topology
/-- Strict lower bound for every admissible tuning. -/
theorem coefficient_gt_four {p h a c : ℝ} {G : ℕ} (hp : 0 ≤ p) (hh : 0 ≤ h)
    (H : Admissible p h a G c) : 4 < K p h a G c ^ 2 := by
  obtain ⟨ha,hG,hd,hc⟩ := H
  have hg : (0 : ℝ) < G := by exact_mod_cast hG
  have hl : 0 < log 2 := log_pos (by norm_num)
  have hC : 1 < C p G := by unfold C; linarith [div_pos (by linarith : 0 < p+1) hg]
  have hroot : 1 < sqrt (C p G) := by simpa using sqrt_lt_sqrt (by norm_num : (0:ℝ) ≤ 1) hC
  have hr : 1 / sqrt (C p G) < 1 := (div_lt_iff₀ (by linarith)).2 (by linarith)
  have hden : denominator p h G < 1 := by unfold denominator; linarith [div_nonneg hh (by positivity : 0 ≤ 2*(G:ℝ))]
  have hnum : sqrt a ≤ D p a G + h/sqrt (G*log 2) := by
    unfold D
    linarith [div_nonneg hp (sqrt_nonneg ((G:ℝ)*log 2)), div_nonneg hh (sqrt_nonneg ((G:ℝ)*log 2))]
  have ha' : 1 < sqrt a := by simpa using sqrt_lt_sqrt (by norm_num : (0:ℝ) ≤ 1) ha
  have hc' : sqrt a < c := by
    apply lt_of_lt_of_le _ hc
    apply (lt_div_iff₀ hd).mpr
    exact (mul_lt_of_lt_one_right (by linarith) hden).trans_le hnum
  have hK : 2 < K p h a G c := by
    unfold K A D
    have hc0 : 0 ≤ c := by linarith
    linarith [div_nonneg hp (sqrt_nonneg ((G:ℝ)*log 2)), div_nonneg hh (sqrt_nonneg ((G:ℝ)*log 2)),
      div_nonneg (mul_nonneg hc0 hh) (by positivity : 0 ≤ 2*(G:ℝ))]
  nlinarith [sq_nonneg (K p h a G c - 2)]

/-- At fixed a, the paper chooses the minimum feasible exploration coefficient. -/
private theorem threshold_limit (p h a : ℝ) :
    Tendsto (fun G : ℕ => denominator p h G) atTop (𝓝 1) ∧
    Tendsto (fun G : ℕ => K p h a G (threshold p h a G)) atTop (𝓝 (2*sqrt a)) := by
  have grow : Tendsto (fun G : ℕ => sqrt ((G:ℝ)*log 2)) atTop atTop :=
    tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.atTop_mul_const (log_pos (by norm_num)))
  have small (x : ℝ) : Tendsto (fun G : ℕ => x/sqrt ((G:ℝ)*log 2)) atTop (𝓝 0) := by
    simpa [div_eq_mul_inv] using (tendsto_inv_atTop_zero.comp grow).const_mul x
  have slope : Tendsto (fun G : ℕ => h/(2*(G:ℝ))) atTop (𝓝 0) := by
    simpa [div_div] using tendsto_const_div_atTop_nhds_zero_nat (h/2)
  have cap : Tendsto (fun G : ℕ => C p G) atTop (𝓝 1) := by
    simpa [C] using (tendsto_const_div_atTop_nhds_zero_nat (p+1)).const_add 1
  have den : Tendsto (fun G : ℕ => denominator p h G) atTop (𝓝 1) := by
    simpa [denominator] using ((tendsto_const_nhds (x := (1:ℝ))).div cap.sqrt (by norm_num)).sub slope
  have d : Tendsto (fun G : ℕ => D p a G) atTop (𝓝 (sqrt a)) := by
    simpa [D] using (small p).const_add (sqrt a)
  have c : Tendsto (fun G : ℕ => threshold p h a G) atTop (𝓝 (sqrt a)) := by
    simpa [threshold] using ((d.add (small h)).div den (by norm_num))
  refine ⟨den, ?_⟩
  have H := (d.add c).add ((small h).add (c.mul slope))
  simpa [K, A, two_mul, mul_div_assoc] using H

/-- cor:bb_num_c, coefficient part. The ε characterization exhibits finite
integer warm-up lengths and excludes attainment of four. -/
theorem coefficient_infimum (p h : ℝ) (hp : 0 ≤ p) (hh : 0 ≤ h) :
    (∀ a G c, Admissible p h a G c → 4 < K p h a G c ^ 2) ∧
    ∀ ε : ℝ, 0 < ε → ∃ a G c, Admissible p h a G c ∧ K p h a G c ^ 2 < 4+ε := by
  refine ⟨fun _ _ _ => coefficient_gt_four hp hh, ?_⟩
  intro ε hε
  let a := 1+ε/8
  have ha : 1 < a := by dsimp [a]; linarith
  obtain ⟨den,Klim⟩ := threshold_limit p h a
  have lim := Klim.pow 2
  have hlim : (2*sqrt a)^2 < 4+ε := by
    rw [mul_pow, sq_sqrt (by linarith)]
    dsimp [a]; linarith
  have H := (den.eventually (lt_mem_nhds (by norm_num : (0:ℝ)<1))).and
    ((lim.eventually (gt_mem_nhds hlim)).and (eventually_gt_atTop 0))
  obtain ⟨G, hd, hc, hG⟩ := H.exists
  exact ⟨a,G,threshold p h a G,⟨ha,hG,hd,le_rfl⟩,by simpa using hc⟩
end Journal.BB

namespace Journal.BB
open MeasureTheory Real
/-- The policy and observation horizon are quantified after the tuning,
as in eq:BB_numerical_regret_bound. -/
theorem numerical_regret {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
    {P : Measure Ω} [IsProbabilityMeasure P] (E : Model ι Ω P) (p : ℝ)
    (hp : ∀ i, E.mass i ≤ p) (h : ℕ) (ε : ℝ) (hε : 0 < ε) :
    ∃ a G c C₀, Admissible p h a G c ∧ 0 < C₀ ∧ ∀ star, (∀ i, E.μ i ≤ E.μ star) →
    ∀ (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h), Follows (P:=P) (indices E G c act) act plans → ∀ n : ℕ,
      regret P (fun i => E.μ star-E.μ i) act G n ≤
        C₀*(∑ i : ι, (E.μ star-E.μ i)) +
        (4+ε)*log ((Fintype.card ι*G+n:ℕ)+1:ℝ)*(∑ i, 1/(E.μ star-E.μ i)) := by
  classical
  let i := Classical.arbitrary ι
  have p0 := (add_pos (E.αpos i) (E.βpos i)).le.trans (hp i)
  obtain ⟨a,G,c,ad,small⟩ := (coefficient_infimum p h p0 (Nat.cast_nonneg _)).2 ε hε
  refine ⟨a,G,c,(G:ℝ)+1+failureBudget (Fintype.card ι) G (2*a),ad,?_,?_⟩
  · have hs := failureBudget_nonneg (Fintype.card ι) G (2*a)
    positivity
  · intro star hbest act plans policy n
    apply (regret_bound E star hbest p a c G h hp ad act plans policy n).trans
    have H : 0 ≤ ∑ i, 1/(E.μ star-E.μ i) := Finset.sum_nonneg fun i _ => one_div_nonneg.mpr (sub_nonneg.mpr (hbest i))
    gcongr
    exact log_nonneg (by norm_num; positivity)
end Journal.BB
