import Mathlib

/-! The finite-horizon objective in eq:mpb_optimization. Time zero is the
first predicted action. The remaining `h = N - 1` actions have type `Fin h`. -/
namespace Journal
open Finset
noncomputable section
variable {ι : Type*} [Fintype ι]

abbrev Allocation (ι : Type*) [Fintype ι] := stdSimplex ℝ ι

structure Plan (ι : Type*) [Fintype ι] (h : ℕ) where
  first : Allocation ι
  tail : Fin h → Allocation ι

def past {h : ℕ} (q : Plan ι h) (s : Fin h) (i : ι) : ℝ :=
  ∑ t ∈ Iio s, (q.tail t).val i

/-- Extension in the first allocation, used to take partial derivatives. -/
def objectiveAt {h : ℕ} (index : ι → ℝ → ℝ) (q : Plan ι h) (x : ι → ℝ) : ℝ :=
  (∑ i, x i * index i 0) +
    ∑ s, ∑ i, (q.tail s).val i * index i (x i + past q s i)

def Optimal {h : ℕ} (index : ι → ℝ → ℝ) (q : Plan ι h) : Prop :=
  ∀ r : Plan ι h, objectiveAt index r r.first.val ≤ objectiveAt index q q.first.val

def marginal {h : ℕ} (index : ι → ℝ → ℝ) (q : Plan ι h) (i : ι) : ℝ :=
  index i 0 + ∑ s, (q.tail s).val i * deriv (index i) (q.first.val i + past q s i)

lemma weight_le_one (x : Allocation ι) (i : ι) : x.val i ≤ 1 := by
  rw [← x.property.2]
  exact single_le_sum (fun j _ => x.property.1 j) (mem_univ i)

lemma allocation_mem {h : ℕ} (q : Plan ι h) (s : Fin h) (i : ι) :
    q.first.val i + past q s i ∈ Set.Icc (0 : ℝ) (h + 1) := by
  constructor
  · exact add_nonneg (q.first.property.1 i) (sum_nonneg fun t _ => (q.tail t).property.1 i)
  · have hb : past q s i ≤ ∑ _t ∈ Iio s, (1 : ℝ) :=
      sum_le_sum fun t _ => weight_le_one (q.tail t) i
    have hc : (Iio s).card ≤ h := by simp
    simp only [sum_const, nsmul_eq_mul, mul_one] at hb
    linarith [weight_le_one q.first i, (Nat.cast_le (α := ℝ)).mpr hc]
end
end Journal
