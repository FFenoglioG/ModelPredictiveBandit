import Journal.BB.Concentration

namespace Journal.BB
open MeasureTheory ProbabilityTheory Finset Real Filter Topology
noncomputable section

/-- An endpoint for each geometric block of observation counts. -/
private def block (q : ℝ) (hq : 1 < q) (m : ℕ) :=
  Nat.find (exists_nat_pow_near (x := ((max 1 m : ℕ) : ℝ))
    (by exact_mod_cast le_max_left 1 m) hq)

private theorem block_spec {q : ℝ} (hq : 1 < q) {m : ℕ} (hm : 1 ≤ m) :
    q^(block q hq m) ≤ m ∧ (m:ℝ) < q^(block q hq m+1) := by
  simpa [block, max_eq_right hm] using Nat.find_spec
    (exists_nat_pow_near (x := ((max 1 m : ℕ) : ℝ)) (by exact_mod_cast le_max_left 1 m) hq)

def peelWeight (b q : ℝ) (k : ℕ) :=
  (log (k+1)/log q + 2)*(k+1:ℝ)^(-2*b^2) + (k:ℝ)*(k+1:ℝ)^(-(4:ℝ))

theorem peel_summable {b q : ℝ} (hb : 1 < 2*b^2) (hq : 1 < q) :
    Summable (peelWeight b q) := by
  let e := (2*b^2-1)/2
  have he : 0 < e := by dsimp [e]; linarith
  have powSum (d : ℝ) (hd : d < -1) : Summable (fun k : ℕ => (k+1:ℝ)^d) := by
    simpa using (summable_nat_add_iff 1).mpr (Real.summable_nat_rpow.mpr hd)
  have summ := (powSum (e-2*b^2) (by dsimp [e]; linarith)).mul_left (1/(e*log q))
  have summ' := ((powSum (-2*b^2) (by linarith)).mul_left 2)
  change Summable (fun k : ℕ => (log (k+1)/log q + 2)*(k+1:ℝ)^(-2*b^2) + failureWeight 4 k)
  apply Summable.add _ (failure_summable (by norm_num : (2:ℝ)<4))
  apply Summable.of_nonneg_of_le _ _ (summ.add summ')
  · intro k
    have := log_pos hq
    have := log_nonneg (by norm_num : 1 ≤ (k+1:ℝ))
    positivity
  intro k
  have H := div_le_div_of_nonneg_right (log_le_rpow_div (by positivity : 0 ≤ (k+1:ℝ)) he) (log_pos hq).le
  have HH := mul_le_mul_of_nonneg_right H (rpow_nonneg (by positivity : 0 ≤ (k+1:ℝ)) (-2*b^2))
  change (log (k+1)/log q+2)*(k+1:ℝ)^(-2*b^2) ≤
    1/(e*log q)*(k+1:ℝ)^(e-2*b^2)+2*(k+1:ℝ)^(-2*b^2)
  rw [show e-2*b^2 = e+(-2*b^2) by ring, rpow_add (by positivity),add_mul]
  apply add_le_add_left
  apply HH.trans_eq
  field_simp [he.ne', (log_pos hq).ne']

/-- One-sided time-uniform concentration. A fixed endpoint costs one sharp
Hoeffding bound per geometric block. The short remaining increment costs
at most (k+1)^(-4) for each of the k possible counts. -/
theorem peel_bound {Ω ι : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    (E : Model ι Ω P) (i : ι) {s b : ℝ} (hb : 0 < b) (hbs : b < s) (k : ℕ) :
    let q := 1+(s-b)^2/2
    P.real {ω | ∃ m ∈ Icc 1 k, s*sqrt (log (k+1)/m) < E.μ i-average (E.reward i) m ω}
        ≤ peelWeight b q k := by
  intro q
  have hd : 0 < s-b := sub_pos.mpr hbs
  have hq : 1 < q := by dsimp [q]; nlinarith [sq_pos_of_pos hd]
  have q0 := zero_lt_one.trans hq
  let l := log (k+1:ℝ)
  have hl : 0 ≤ l := log_nonneg (by norm_num)
  let J := ⌈l/log q⌉₊
  let base (j : ℕ) := ⌈q^j⌉₊
  let j (m : ℕ) := block q hq m
  let S (v : Finset ℕ) (ω : Ω) := -(∑ t ∈ v, (E.reward i t ω-E.μ i))
  let A (t : ℕ) := {ω | b*sqrt (base t*l) ≤ S (range (base t)) ω}
  let D (m : ℕ) := {ω | (s-b)*sqrt (m*l) ≤ S (range m \ range (base (j m))) ω}
  have basePos (t : ℕ) : 0 < base t := Nat.ceil_pos.mpr (pow_pos q0 _)
  have facts (m : ℕ) (hm : m ∈ Icc 1 k) :
      j m ≤ J ∧ base (j m) ≤ m ∧ (m:ℝ)-base (j m) ≤ (q-1)*m := by
    obtain ⟨hm1,hmk⟩ := mem_Icc.mp hm
    obtain ⟨lo,up⟩ := block_spec hq hm1
    change q^(j m) ≤ m at lo
    change (m:ℝ) < q^(j m+1) at up
    have lj := log_le_log (pow_pos q0 _) (lo.trans (show (m:ℝ) ≤ k+1 by exact_mod_cast (by omega : m ≤ k+1)))
    rw [log_pow] at lj
    have lj' : (j m:ℝ)*log q ≤ l := by simpa [l] using lj
    have jb : (j m:ℝ) ≤ (J:ℝ) := ((le_div_iff₀ (log_pos hq)).mpr lj').trans (Nat.le_ceil _)
    have bb : base (j m) ≤ m := Nat.ceil_le.mpr lo
    have bm := Nat.le_ceil (q^(j m))
    rw [pow_succ] at up
    refine ⟨by exact_mod_cast jb, bb, ?_⟩
    nlinarith [mul_le_mul_of_nonneg_right bm q0.le,
      mul_le_mul_of_nonneg_left (Nat.cast_le.mpr bb : (base (j m):ℝ) ≤ m) (sub_nonneg.mpr hq.le)]
  have split : {ω | ∃ m ∈ Icc 1 k, s*sqrt (l/m) < E.μ i-average (E.reward i) m ω}
        ⊆ (⋃ t ∈ range (J+1), A t) ∪ (⋃ m ∈ Icc 1 k, D m) := by
    rintro ω ⟨m,hm,hw⟩
    obtain ⟨jj,bb,_⟩ := facts m hm
    by_cases B : ω ∈ A (j m)
    · exact Or.inl (Set.mem_iUnion₂.mpr ⟨j m,mem_range.mpr (by omega),B⟩)
    apply Or.inr
    apply Set.mem_iUnion₂.mpr
    refine ⟨m,hm,?_⟩
    have mp : (0:ℝ) < m := by exact_mod_cast (mem_Icc.mp hm).1
    have iden : (m:ℝ)*sqrt (l/m) = sqrt (m*l) := by
      nth_rw 1 [←sqrt_sq mp.le]; rw [←sqrt_mul (sq_nonneg _)]
      congr 1; field_simp
    have avg : (E.μ i-average (E.reward i) m ω)*m = S (range m) ω := by
      simp [S, average,sum_sub_distrib]; field_simp
    have big := mul_lt_mul_of_pos_right hw mp
    rw [avg, mul_assoc, mul_comm (sqrt _) (m:ℝ), iden] at big
    have add : S (range m \ range (base (j m))) ω + S (range (base (j m))) ω = S (range m) ω := by
      dsimp [S]; rw [←neg_add, sum_sdiff (range_mono bb)]
    change ¬ b*sqrt (base (j m)*l) ≤ _ at B
    change _ ≤ S _ ω
    have roots := mul_le_mul_of_nonneg_left (sqrt_le_sqrt (mul_le_mul_of_nonneg_right
      (Nat.cast_le.mpr bb : (base (j m):ℝ) ≤ m) hl)) hb.le
    linarith [lt_of_not_ge B]
  have aBound (t : ℕ) : P.real (A t) ≤ (k+1:ℝ)^(-2*b^2) := by
    have bp : (0:ℝ) < base t := by exact_mod_cast basePos t
    apply (sum_tail E i (range (base t)) (x:=b*sqrt (base t*l)) (by positivity)).2.trans_eq
    rw [rpow_def_of_pos (by positivity),card_range,mul_pow, sq_sqrt (by positivity)]
    congr 1; field_simp; ring
  have dBound (m : ℕ) (hm : m ∈ Icc 1 k) : P.real (D m) ≤ (k+1:ℝ)^(-(4:ℝ)) := by
    obtain ⟨_,bb,short⟩ := facts m hm
    by_cases same : base (j m) = m
    · have mp : (0:ℝ) < m := by exact_mod_cast (mem_Icc.mp hm).1
      have lp : 0 < l := log_pos (by have km : (m:ℝ) ≤ k := Nat.cast_le.mpr (mem_Icc.mp hm).2; linarith)
      have pos := mul_pos hd (sqrt_pos.2 (mul_pos mp lp))
      have empty : D m = ∅ := by
        apply Set.eq_empty_iff_forall_notMem.mpr
        intro ω
        change ¬ (s-b)*sqrt (m*l) ≤ -∑ t ∈ range m \ range (base (j m)), _
        simpa only [same,sdiff_self,bot_eq_empty,sum_empty,neg_zero] using not_le.mpr pos
      rw [empty,measureReal_empty]; positivity
    apply (sum_tail E i (range m \ range (base (j m))) (x:=(s-b)*sqrt (m*l)) (by positivity)).2.trans
    rw [rpow_def_of_pos (by positivity),exp_le_exp,card_sdiff_of_subset (range_mono bb),
      card_range,card_range,Nat.cast_sub bb,mul_pow,sq_sqrt (by positivity)]
    have den : (0:ℝ) < m-base (j m) := sub_pos.mpr (Nat.cast_lt.mpr (lt_of_le_of_ne bb same))
    rw [div_le_iff₀ den]
    dsimp [q] at short
    nlinarith [mul_le_mul_of_nonneg_right short hl]
  apply (measureReal_mono (μ:=P) split).trans
  apply (measureReal_union_le ..).trans
  apply (add_le_add (measureReal_biUnion_finset_le ..) (measureReal_biUnion_finset_le ..)).trans
  apply (add_le_add (sum_le_sum (fun t _ => aBound t)) (sum_le_sum (fun m hm => dBound m hm))).trans
  simp only [sum_const, nsmul_eq_mul,card_range,Nat.card_Icc,Nat.add_sub_cancel,
    Nat.cast_add,Nat.cast_one,peelWeight]
  have jc := Nat.ceil_lt_add_one (div_nonneg hl (log_pos hq).le)
  apply add_le_add_left
  apply mul_le_mul_of_nonneg_right _ (by positivity)
  change (J:ℝ)+1 ≤ l/log q+2
  change (J:ℝ) < l/log q+1 at jc
  linarith

end
end Journal.BB
