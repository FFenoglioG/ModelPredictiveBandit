import Mathlib

namespace Journal
noncomputable section
open Real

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
