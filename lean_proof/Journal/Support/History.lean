import Journal.Support.Regret
import Journal.Support.Indices

namespace Journal
open MeasureTheory ProbabilityTheory Real Finset
noncomputable section
variable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι] [Nonempty ι]

def empirical (X : ι → ℕ → Ω → ℝ) (G : ℕ) (act : ℕ → Ω → ι) (t : ℕ) (ω : Ω) (i : ι) :=
  average (X i) (count G act t ω i) ω

def posterior (p prior n r : ℝ) := (p*prior + n*r)/(p+n)

def state (X : ι → ℕ → Ω → ℝ) (p prior : ι → ℝ) (offset : ℝ)
    (G : ℕ) (act : ℕ → Ω → ι) (t : ℕ) (ω : Ω) (i : ι) : IndexState :=
  let n : ℝ := count G act t ω i
  let r := empirical X G act t ω i
  ⟨p i+n, posterior (p i) (prior i) n r, r, offset⟩

end
end Journal
