import Mathlib

namespace Journal
noncomputable section
open Real

namespace BB
def C (p G : ℝ) := 1 + (p+1)/G
def D (p a G : ℝ) := sqrt a + p/sqrt (G*log 2)
def A (h G c : ℝ) := h/sqrt (G*log 2) + c*h/(2*G)
def K (p h a G c : ℝ) := D p a G + c + A h G c
def denominator (p h G : ℝ) := 1/sqrt (C p G) - h/(2*G)
def threshold (p h a G : ℝ) := (D p a G + h/sqrt (G*log 2))/denominator p h G
def Admissible (p h a : ℝ) (G : ℕ) (c : ℝ) : Prop :=
  1 < a ∧ 0 < G ∧ 0 < denominator p h G ∧ threshold p h a G ≤ c
end BB

namespace NIG
def C (p G : ℝ) := 1 + p/G
def D (σ B a G : ℝ) := sqrt (2*a)*σ + B/sqrt (G*log 2)
def A (σ B h a G : ℝ) := D σ B a G * (1+2*h/G)
def eta (h G : ℝ) := h/(2*G)
def threshold (σ B p h a G floor : ℝ) :=
  A σ B h a G * sqrt (C p G) / (floor*(1-eta h G))
def L (σ B h a G c H : ℝ) := A σ B h a G + c*H*(1+eta h G)
end NIG
end
end Journal
