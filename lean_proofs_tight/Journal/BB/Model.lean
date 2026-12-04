import Journal.Support.Execution

namespace Journal.BB
open MeasureTheory ProbabilityTheory Finset Real
noncomputable section
variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

structure Model (ι Ω : Type*) [MeasurableSpace Ω] (P : Measure Ω) where
  reward : ι → ℕ → Ω → ℝ
  μ : ι → ℝ
  α : ι → ℝ
  β : ι → ℝ
  αpos : ∀ i, 0 < α i
  βpos : ∀ i, 0 < β i
  measurable : ∀ i j, Measurable (reward i j)
  independent : ∀ i, iIndepFun (reward i) P
  bernoulli : ∀ i j, ∀ᵐ ω ∂P, reward i j ω = 0 ∨ reward i j ω = 1
  expectation : ∀ i j, ∫ ω, reward i j ω ∂P = μ i

def Model.mass (E : Model ι Ω P) (i : ι) := E.α i + E.β i
def Model.prior (E : Model ι Ω P) (i : ι) := E.α i / E.mass i

omit [Fintype ι] [Nonempty ι] in
lemma Model.mean_unit (E : Model ι Ω P) (i : ι) : E.μ i ∈ Set.Icc (0:ℝ) 1 := by
  have unit : ∀ᵐ ω ∂P, E.reward i 0 ω ∈ Set.Icc (0:ℝ) 1 := by
    filter_upwards [E.bernoulli i 0] with ω H
    rcases H with H|H <;> simp [H]
  rw [← E.expectation i 0]
  refine ⟨integral_nonneg_of_ae (unit.mono fun _ H => H.1),?_⟩
  simpa using integral_mono_of_nonneg (unit.mono fun _ H => H.1) (integrable_const (1:ℝ))
    (unit.mono fun _ H => H.2)

def indices (E : Model ι Ω P) (G : ℕ) (c : ℝ) (act : ℕ → Ω → ι) (t : ℕ) (ω : Ω) (i : ι) :=
  index (state E.reward E.mass E.prior 1 G act t ω i) (c*sqrt (log ((@clock ι _ G t:ℝ)+1)))

omit [MeasurableSpace Ω] in
lemma avg_unit (X : ℕ → Ω → ℝ) (n : ℕ) (hn : 0 < n) (ω : Ω)
    (H : ∀ j, X j ω ∈ Set.Icc (0:ℝ) 1) : average X n ω ∈ Set.Icc (0:ℝ) 1 := by
  have hn' : 0 < (n:ℝ) := by exact_mod_cast hn
  refine ⟨div_nonneg (sum_nonneg fun j _ => (H j).1) hn'.le, (div_le_one hn').mpr ?_⟩
  simpa using sum_le_sum (s:=range n) (fun j _ => (H j).2)

end
end Journal.BB
