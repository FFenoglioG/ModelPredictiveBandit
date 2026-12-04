import Journal.BB.Concentration

namespace Journal.BB
open Finset MeasureTheory Real Filter Topology
noncomputable section
open Classical

private theorem last_occurrence (p : ℕ → Prop) (n : ℕ) (pos : 0 < rounds p n) :
    ∃ t < n, p t ∧ rounds p n = rounds p t+1 := by
  induction n with
  | zero => simp [rounds] at pos
  | succ n ih =>
    rw [rounds_succ] at pos ⊢
    by_cases h : p n
    · exact ⟨n,by omega,h,by simp [h]⟩
    · simp [h] at pos ⊢
      obtain ⟨t,ht,pt,eq⟩ := ih pos
      exact ⟨t,by omega,pt,eq⟩

/-- Last pull of an arm pulled most often after warm-up. -/
theorem heavy_pull {ι : Type*} [Fintype ι] [Nonempty ι] (act : ℕ → ι) (n : ℕ) (hn : 0 < n) :
    ∃ t < n, n ≤ Fintype.card ι * (rounds (fun s => act s=act t) t+1) := by
  let R (i : ι) (t : ℕ) := rounds (fun s => act s=i) t
  have total (t : ℕ) : ∑ i, R i t = t := by
    induction t with
    | zero => simp [R,rounds]
    | succ t ih => simpa [R,rounds_succ,sum_add_distrib] using ih
  obtain ⟨j,_,hj⟩ := exists_mem_eq_sup' (s:=univ) univ_nonempty (fun i => R i n)
  have maxs (i : ι) : R i n ≤ R j n := hj ▸ le_sup' (fun i => R i n) (mem_univ i)
  have large := sum_le_sum (s:=univ) (fun i _ => maxs i)
  rw [total] at large
  simp only [sum_const,card_univ,smul_eq_mul] at large
  have pos : 0 < R j n := by by_contra! h; simp [show R j n = 0 by omega] at large; omega
  obtain ⟨t,ht,eq,val⟩ := last_occurrence (fun s => act s=j) n pos
  exact ⟨t,ht,by rwa [eq,←val]⟩

variable {ι Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- Every arm's full prefix sequence eventually stays in a prescribed
empirical confidence interval. This event also controls random subsequences. -/
theorem eventually_accurate (E : Model ι Ω P) (i : ι) {ε : ℝ} (he : 0 < ε) :
    ∀ᵐ ω ∂P, ∀ᶠ m : ℕ in atTop, |average (E.reward i) m ω-E.μ i| ≤ ε := by
  let bad (m : ℕ) := {ω | ε < |average (E.reward i) m ω-E.μ i|}
  have bound (m : ℕ) : P.real (bad m) ≤ 2*exp (-2*ε^2)^m := by
    cases m with
    | zero =>
      have := measureReal_le_one (μ:=P) (s:=bad 0)
      simpa using this.trans (by norm_num : (1:ℝ) ≤ 2)
    | succ m =>
      have H := prefix_tail E i (m+1) (by omega) ε he.le
      have sub : bad (m+1) ⊆ {ω | ε < average (E.reward i) (m+1) ω-E.μ i} ∪
          {ω | ε < E.μ i-average (E.reward i) (m+1) ω} := by
        intro ω h
        change ε < |average (E.reward i) (m+1) ω-E.μ i| at h
        rcases lt_abs.mp h with up|low
        · exact Or.inl up
        · exact Or.inr (by dsimp only [Set.mem_setOf_eq]; linarith)
      apply ((measureReal_mono (μ:=P) sub).trans (measureReal_union_le ..)).trans
      apply (add_le_add H.1 H.2).trans_eq
      rw [←exp_nat_mul,two_mul]; congr 2 <;> ring
  have sm := (summable_geometric_of_lt_one (exp_pos (-2*ε^2)).le
    (exp_lt_one_iff.mpr (by nlinarith [sq_pos_of_pos he]))).mul_left 2
  have sb := Summable.of_nonneg_of_le (fun _ => measureReal_nonneg) bound sm
  have H := ae_eventually_notMem (μ:=P) (s:=bad) (by
    have ident (m : ℕ) := (ofReal_measureReal (μ:=P) (s:=bad m) (measure_ne_top P _)).symm
    simp_rw [ident]
    rw [←ENNReal.ofReal_tsum_of_nonneg (fun _ => measureReal_nonneg) sb]; finiteness)
  filter_upwards [H] with ω hw
  exact hw.mono fun m hm => le_of_not_gt hm

/-- The two log normalizations used in the calendar-horizon lower bound. -/
theorem log_ratios (C : ℝ) (hc : 0 < C) :
    Tendsto (fun n : ℕ => log ((n:ℝ)/C)/log n) atTop (𝓝 1) ∧
    Tendsto (fun n : ℕ => log (n+1:ℝ)/log n) atTop (𝓝 1) := by
  have logtop := tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop (R:=ℝ))
  have small : Tendsto (fun n : ℕ => log C/log n) atTop (𝓝 0) := tendsto_const_nhds.div_atTop logtop
  have corr := tendsto_log_nat_add_one_sub_log.div_atTop logtop
  constructor
  · apply (show Tendsto (fun n : ℕ => 1-log C/log n) atTop (𝓝 1) by simpa using small.const_sub 1).congr'
    filter_upwards [eventually_gt_atTop 1] with n hn
    have np : 1 < (n:ℝ) := by exact_mod_cast hn
    rw [log_div (by linarith) hc.ne',sub_div,div_self (log_pos np).ne']
  · apply (show Tendsto (fun n : ℕ => (log (n+1:ℝ)-log n)/log n+1) atTop (𝓝 1) by
      simpa using corr.add_const 1).congr'
    filter_upwards [eventually_gt_atTop 1] with n hn
    have np : 1 < (n:ℝ) := by exact_mod_cast hn
    rw [sub_div,div_self (log_pos np).ne']; ring

end
end Journal.BB
