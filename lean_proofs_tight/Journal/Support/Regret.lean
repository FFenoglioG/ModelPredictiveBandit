import Journal.Common.SuboptimalCounting
import Journal.Common.MeasurablePlan
import Journal.Common.MarginalScore
import Journal.Support.Concentration

namespace Journal
open MeasureTheory Real Finset
noncomputable section
open Classical
variable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι] [Nonempty ι]
variable {P : Measure Ω} [IsProbabilityMeasure P]

def count (G : ℕ) (act : ℕ → Ω → ι) (t : ℕ) (ω : Ω) (i : ι) :=
  G + rounds (fun s => act s ω = i) t

def clock {ι : Type*} [Fintype ι] (G t : ℕ) := Fintype.card ι * G + t + 1
-- The arm type determines the warm-up offset M G.
omit [MeasurableSpace Ω] in
lemma count_valid (G : ℕ) (act : ℕ → Ω → ι) (t : ℕ) (ω : Ω) (i : ι) :
    G ≤ count G act t ω i ∧ count G act t ω i ≤ @clock ι _ G t := by
  have H : rounds (fun s => act s ω = i) t ≤ t := by
    simpa [rounds] using (card_le_card (filter_subset (fun s => act s ω = i) (range t)))
  have hM : 0 < Fintype.card ι := Fintype.card_pos
  unfold count clock
  constructor <;> nlinarith

def regret (P : Measure Ω) (gap : ι → ℝ) (act : ℕ → Ω → ι) (G n : ℕ) : ℝ :=
  ∑ i, gap i * ∫ ω, (count G act n ω i : ℝ) ∂P

/-- A realized trajectory of the exact planner. Any conditional uniform draw
from the largest coordinates satisfies the membership condition almost surely. -/
def Follows {h : ℕ} (indices : ℕ → Ω → ι → ℝ → ℝ) (act : ℕ → Ω → ι)
    (plans : ℕ → Ω → Plan ι h) : Prop :=
  (∀ i t, MeasurableSet {ω | act t ω = i}) ∧
  ∀ᵐ ω ∂P, ∀ t, Optimal (indices t ω) (plans t ω) ∧ act t ω ∈ leaders (plans t ω).first

omit [Nonempty ι] in
lemma good_measurable (X : ι → ℕ → Ω → ℝ) (μ : ι → ℝ) (r : ℕ → ℝ) (k : ℕ)
    (hm : ∀ i j, Measurable (X i j)) : MeasurableSet (good X μ r k) := by
  simp only [good,Set.setOf_forall]
  refine MeasurableSet.iInter fun i => MeasurableSet.iInter fun m => MeasurableSet.iInter fun _ => ?_
  apply measurableSet_le _ measurable_const
  unfold average
  fun_prop

def failureWeight (b : ℝ) (k : ℕ) := (k:ℝ)*(k+1:ℝ)^(-b)

lemma failure_summable {b : ℝ} (hb : 2 < b) : Summable (failureWeight b) := by
  have H := (summable_nat_add_iff 1).mpr (Real.summable_nat_rpow.mpr (by linarith : 1-b < -1))
  apply Summable.of_nonneg_of_le (fun _ => mul_nonneg (Nat.cast_nonneg _) (rpow_nonneg (by positivity) _)) _ H
  intro k
  simp only [Nat.cast_add,Nat.cast_one]
  rw [sub_eq_add_neg, rpow_add (by positivity), rpow_one]
  exact mul_le_mul_of_nonneg_right (by linarith) (rpow_nonneg (by positivity) _)

/-- The first optimization round is k = MG+1. -/
def failureBudget (M G : ℕ) (b : ℝ) :=
  2*(M:ℝ)*(∑' t, failureWeight b (M*G+t+1))

lemma failureBudget_nonneg (M G : ℕ) (b : ℝ) : 0 ≤ failureBudget M G b := by
  apply mul_nonneg (by positivity)
  exact tsum_nonneg fun _ => by unfold failureWeight; positivity

omit [Nonempty ι] [IsProbabilityMeasure P] in
lemma bad_budget (bad : ℕ → Set Ω) (G : ℕ) (b : ℝ) (hb : 2 < b)
    (hbad : ∀ t, P.real (bad t) ≤ 2*Fintype.card ι*failureWeight b (@clock ι _ G t)) :
    Summable (fun t => P.real (bad t)) ∧ (∑' t, P.real (bad t)) ≤ failureBudget (Fintype.card ι) G b := by
  have inj : Function.Injective (@clock ι _ G) := by intro x y he; unfold clock at he; omega
  have bound := ((failure_summable hb).comp_injective inj).mul_left (2*(Fintype.card ι : ℝ))
  have hs := Summable.of_nonneg_of_le (fun _ => measureReal_nonneg) hbad bound
  exact ⟨hs,(hs.tsum_le_tsum hbad bound).trans_eq (tsum_mul_left ..)⟩

omit [Nonempty ι] [IsProbabilityMeasure P] in
/-- The gap-dependent pull estimate summed against the positive gaps. -/
theorem sum_regret (μ : ι → ℝ) (star : ι) (hbest : ∀ i, μ i ≤ μ star)
    (G n : ℕ) (act : ℕ → Ω → ι) (C K l : ℝ)
    (hcnt : ∀ i, 0 < μ star-μ i → (∫ ω, (count G act n ω i:ℝ) ∂P) ≤
      C + K*l/(μ star-μ i)^2) :
    regret P (fun i => μ star-μ i) act G n ≤
      C*(∑ i, (μ star-μ i)) + K*l*(∑ i : ι, 1/(μ star-μ i)) := by
  unfold regret
  rw [mul_sum,mul_sum,←sum_add_distrib]
  apply sum_le_sum
  intro i _
  rcases (hbest i).eq_or_lt with he|hlt
  · simp [he]
  · have hd := sub_pos.mpr hlt
    apply (mul_le_mul_of_nonneg_left (hcnt i hd) hd.le).trans_eq
    field_simp

/-- The expected regret proof uses the same bad event for every arm. Keeping
that event here allows the gap-independent corollary to charge a failed
decision once over the whole bandit. -/
def RunBound (P : Measure Ω) (gap : ι → ℝ) (G : ℕ) (act : ℕ → Ω → ι) (budget K : ℝ) : Prop :=
  (∀ i t, MeasurableSet {ω | act t ω = i}) ∧
  ∃ (bad : ℕ → Set Ω) (L : Ω → ℝ), (∀ t, MeasurableSet (bad t)) ∧
    Summable (fun t => P.real (bad t)) ∧ (∑' t, P.real (bad t)) ≤ budget ∧
    (∀ᵐ ω ∂P, 0 ≤ L ω) ∧ Integrable (fun ω => (L ω)^2) P ∧ (∫ ω, (L ω)^2 ∂P) ≤ K ∧
    ∀ᵐ ω ∂P, ∀ t, ω ∉ bad t → ∀ i, act t ω = i →
      gap i ≤ L ω * sqrt (log ((@clock ι _ G t:ℝ)+1)/(count G act t ω i))

omit [Nonempty ι] [IsProbabilityMeasure P] in
theorem RunBound.mono {gap : ι → ℝ} {G : ℕ} {act : ℕ → Ω → ι} {b k B K : ℝ}
    (H : RunBound P gap G act b k) (hb : b ≤ B) (hk : k ≤ K) : RunBound P gap G act B K := by
  obtain ⟨hm,bad,L,hm',hs,hb',hL,hi,hk',h⟩ := H
  exact ⟨hm,bad,L,hm',hs,hb'.trans hb,hL,hi,hk'.trans hk,h⟩

omit [Nonempty ι] [IsProbabilityMeasure P] in
/-- The selected arm's gap on the common concentration event. -/
theorem run_bound_of_scores {h : ℕ} (μ : ι → ℝ) (star : ι)
    (G : ℕ) (act : ℕ → Ω → ι) (plans : ℕ → Ω → Plan ι h)
    (I : ℕ → Ω → ι → ℝ → ℝ) (policy : Follows (P:=P) I act plans)
    (hdiff : ∀ᵐ ω ∂P, ∀ t i z, z ∈ Set.Icc (0:ℝ) (h+1) → DifferentiableAt ℝ (I t ω i) z)
    (bad : ℕ → Set Ω) (hb : ∀ t, MeasurableSet (bad t)) (hs : Summable (fun t => P.real (bad t)))
    (L : Ω → ℝ) (hL : ∀ᵐ ω ∂P, 0 ≤ L ω) (hInt : Integrable (fun ω => (L ω)^2) P)
    (hscores : ∀ᵐ ω ∂P, ∀ t, ω ∉ bad t →
      μ star ≤ marginal (I t ω) (plans t ω) star ∧ ∀ i, marginal (I t ω) (plans t ω) i ≤
        μ i + L ω * sqrt (log ((@clock ι _ G t:ℝ)+1)/(count G act t ω i))) :
    ∀ budget K, (∑' t, P.real (bad t)) ≤ budget → (∫ ω, L ω^2 ∂P) ≤ K →
      RunBound P (fun i => μ star-μ i) G act budget K := by
  intro budget K hbudget hK
  refine ⟨policy.1,bad,L,hb,hs,hbudget,hL,hInt,hK,?_⟩
  filter_upwards [policy.2,hdiff,hscores] with ω ho hd hh
  intro t hg i hsel
  have hm := (mem_filter.mp (ho t).2).2
  rw [hsel] at hm
  have H := (marginal_score _ _ (ho t).1 (hd t)).2 i hm star
  linarith [(hh t hg).1,(hh t hg).2 i]

theorem RunBound.regret {μ : ι → ℝ} {star : ι} (hbest : ∀ i, μ i ≤ μ star)
    {G : ℕ} (hG : 0 < G) {act : ℕ → Ω → ι} {budget K : ℝ}
    (H : RunBound P (fun i => μ star-μ i) G act budget K) (n : ℕ) :
    regret P (fun i => μ star-μ i) act G n ≤
      (G+1+budget)*(∑ i : ι, (μ star-μ i)) +
      K*log ((Fintype.card ι*G+n:ℕ)+1:ℝ)*(∑ i : ι, 1/(μ star-μ i)) := by
  obtain ⟨hp,bad,L,hb,hs,hbudget,hL,hi,hK,hgap⟩ := H
  apply sum_regret μ star hbest
  intro i hd
  let start := Fintype.card ι*G
  let radius (t : ℕ) (ω : Ω) := L ω*sqrt (log ((@clock ι _ G t:ℝ)+1)/(count G act t ω i))
  have raw := suboptimal_counting (P:=P) G start n hG (fun t => {ω | act t ω=i}) bad
    (hp i) hb (μ i) (μ star) (sub_pos.mp hd) L hL hi hs
    (fun _ _ => μ star) (fun t ω => if ω ∈ bad t then μ star else μ i + radius t ω) (by
      filter_upwards [hgap] with ω hh
      intro t _ hsel
      change act t ω=i at hsel
      split_ifs with h
      · exact le_rfl
      · linarith [hh t h i hsel]) (by
      apply ae_of_all
      intro ω t _ hg
      refine ⟨le_rfl,?_⟩
      simp only [if_neg hg,radius,count,clock,start,Nat.cast_add,Nat.cast_one]
      ring_nf
      exact le_rfl)
  have raw' : (∫ ω, (count G act n ω i:ℝ) ∂P) ≤ G+1+(∑' t, P.real (bad t)) +
      (∫ ω, L ω^2 ∂P)*log ((Fintype.card ι*G+n:ℕ)+1:ℝ)/(μ star-μ i)^2 := by
    simpa [start,count] using raw
  apply raw'.trans
  gcongr
  exact log_nonneg (by norm_num; positivity)
end
end Journal
