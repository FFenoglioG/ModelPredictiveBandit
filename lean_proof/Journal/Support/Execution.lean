import Journal.Support.History

namespace Journal
open MeasureTheory Finset
noncomputable section
open Classical
variable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι] [Nonempty ι]
variable {P : Measure Ω} [IsProbabilityMeasure P]

/-- Observation history before post-warm-up round t. An arm is represented
by its indicator vector to avoid imposing a measurable-space instance on ι. -/
@[implicit_reducible] def history (X : ι → ℕ → Ω → ℝ) (act : ℕ → Ω → ι) (G t : ℕ) : MeasurableSpace Ω :=
  MeasurableSpace.comap (fun ω =>
    ((fun (i : ι) (j : Fin G) => X i j.val ω),
     fun s : Fin t => ((fun i : ι => decide (act s.val ω = i)),
       X (act s.val ω) (count G act s.val ω (act s.val ω)) ω))) inferInstance

/-- Eq:arm_select as an integral identity on every predecision history event.
The plan is selected from that history and its first allocation induces the
uniform probability on tied leaders. -/
structure UniformRun {h : ℕ} (X : ι → ℕ → Ω → ℝ) (G : ℕ) (I : ℕ → Ω → ι → ℝ → ℝ)
    (act : ℕ → Ω → ι) (plan : ℕ → Ω → Plan ι h) (P : Measure Ω) : Prop where
  observable : ∀ t, history X act G t ≤ ‹MeasurableSpace Ω›
  measurableAction : ∀ i t, MeasurableSet {ω | act t ω=i}
  optimum : ∀ᵐ ω ∂P, ∀ t, Optimal (I t ω) (plan t ω)
  firstAdapted : ∀ t, Measurable[history X act G t] (fun ω => (plan t ω).first)
  tailAdapted : ∀ t s, Measurable[history X act G t] (fun ω => (plan t ω).tail s)
  conditional : ∀ t i (B : Set Ω), MeasurableSet[history X act G t] B →
    P.real (B ∩ {ω | act t ω=i}) = ∫ ω in B, tieProbability (plan t ω).first i ∂P

omit [Nonempty ι] in
theorem UniformRun.follows {h G : ℕ} {X : ι → ℕ → Ω → ℝ} {I : ℕ → Ω → ι → ℝ → ℝ}
    {act : ℕ → Ω → ι} {plan : ℕ → Ω → Plan ι h} (u : UniformRun X G I act plan P) :
    Follows (P:=P) I act plan := by
  have one (t : ℕ) (i : ι) : ∀ᵐ ω ∂P, act t ω = i → i ∈ leaders (plan t ω).first := by
    let B := {ω | i ∉ leaders (plan t ω).first}
    have hm : MeasurableSet[history X act G t] B := by
      change MeasurableSet[history X act G t] ({ω | i ∈ leaders (plan t ω).first}ᶜ)
      apply MeasurableSet.compl
      change MeasurableSet[history X act G t] {ω | i ∈ leaders (plan t ω).first}
      simp only [leaders,Finset.mem_filter,Finset.mem_univ,true_and,Set.setOf_forall]
      let coord j := (measurable_pi_apply j).comp (measurable_subtype_coe.comp (u.firstAdapted t))
      exact MeasurableSet.iInter fun j => measurableSet_le (coord j) (coord i)
    have hz : (∫ ω in B, tieProbability (plan t ω).first i ∂P) = 0 := by
      apply integral_eq_zero_of_ae
      filter_upwards [ae_restrict_mem (u.observable t _ hm)] with ω hω
      exact if_neg hω
    have H := (measureReal_eq_zero_iff).mp ((u.conditional t i B hm).trans hz)
    filter_upwards [measure_eq_zero_iff_ae_notMem.mp H] with ω Hω
    intro he
    by_contra hn
    exact Hω ⟨hn,he⟩
  refine ⟨u.measurableAction,?_⟩
  filter_upwards [u.optimum,ae_all_iff.mpr (fun t => ae_all_iff.mpr (one t))] with ω ho H
  exact fun t => ⟨ho t,H t _ rfl⟩

/-- Warm-up in the arm order of Algorithm 1. After warm-up, the manuscript
horizon T equals M G plus the number of optimization rounds. -/
def calendarRegret (rank : ι ≃ Fin (Fintype.card ι)) (P : Measure Ω) (gap : ι → ℝ)
    (act : ℕ → Ω → ι) (G T : ℕ) :=
  if T < Fintype.card ι*G then ∑ i, gap i * (min G (T-G*(rank i).val) : ℕ)
  else regret P gap act G (T-Fintype.card ι*G)

omit [Nonempty ι] [IsProbabilityMeasure P] in
theorem calendar_bound (rank : ι ≃ Fin (Fintype.card ι)) (gap : ι → ℝ)
    (hg : ∀ i, 0 ≤ gap i) (act : ℕ → Ω → ι) (G T : ℕ) (C K : ℝ)
    (hC : (G:ℝ) ≤ C) (hK : 0 ≤ K) (hp : ∀ n : ℕ, regret P gap act G n ≤
      C*(∑ i, gap i)+K*Real.log ((Fintype.card ι*G+n:ℕ)+1:ℝ)*(∑ i, 1/gap i)) :
    calendarRegret rank P gap act G T ≤ C*(∑ i, gap i)+K*Real.log ((T:ℝ)+1)*(∑ i, 1/gap i) := by
  unfold calendarRegret
  split_ifs with h
  · have H : (∑ i, gap i * (min G (T-G*(rank i).val):ℕ)) ≤ C*(∑ i, gap i) := by
      rw [mul_sum]
      apply sum_le_sum
      intro i _
      rw [mul_comm C]
      exact mul_le_mul_of_nonneg_left ((Nat.cast_le.mpr (min_le_left ..)).trans hC) (hg i)
    apply H.trans (le_add_of_nonneg_right _)
    exact mul_nonneg (mul_nonneg hK (Real.log_nonneg (by norm_num))) (sum_nonneg fun i _ => one_div_nonneg.mpr (hg i))
  · simpa only [Nat.add_sub_of_le (le_of_not_gt h)] using hp (T-Fintype.card ι*G)

end
end Journal

namespace Journal
open Finset
noncomputable section
/-- Each manuscript maximum is the value of a function on a nonempty finite arm set. -/
def largest {ι α : Type*} [Fintype ι] [Nonempty ι] [LinearOrder α] (f : ι → α) :=
  univ.sup' univ_nonempty f

lemma le_largest {ι α : Type*} [Fintype ι] [Nonempty ι] [LinearOrder α] (f : ι → α) (i : ι) :
    f i ≤ largest f := le_sup' f (mem_univ i)
end
end Journal
