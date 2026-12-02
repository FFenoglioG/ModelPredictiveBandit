import Journal.Common.Continuation
import Journal.Support.Tuning

namespace Journal
open Real Finset
noncomputable section
/-- Current precision, posterior mean, empirical mean, and bonus offset.
The offset is one in BB and zero in NIG. -/
structure IndexState where
  precision : ℝ
  mean : ℝ
  empirical : ℝ
  offset : ℝ

def index (s : IndexState) (amplitude z : ℝ) :=
  (s.precision*s.mean + z*s.empirical)/(s.precision+z) +
    amplitude/sqrt (s.precision+s.offset+z)

def bonus (s : IndexState) (amplitude : ℝ) := amplitude/sqrt (s.precision+s.offset)

theorem index_zero (s : IndexState) (amp : ℝ) (hp : 0 < s.precision) :
    index s amp 0 = s.mean + bonus s amp := by simp [index, bonus, ne_of_gt hp]

theorem index_derivative (s : IndexState) (amp z : ℝ) (hp : 0 < s.precision)
    (ho : 0 ≤ s.offset) (hz : 0 ≤ z) :
    HasDerivAt (index s amp)
      (s.precision*(s.empirical-s.mean)/(s.precision+z)^2 -
        (amp/sqrt (s.precision+s.offset+z))/(2*(s.precision+s.offset+z))) z := by
  let k := s.precision
  let b := s.precision + s.offset
  have hk : 0 < k+z := by dsimp [k]; linarith
  have hb : 0 < b+z := by dsimp [b]; linarith
  have hm := (((hasDerivAt_id z).mul_const s.empirical).const_add (k*s.mean)).div
    ((hasDerivAt_id z).const_add k) hk.ne'
  have he := (hasDerivAt_const z amp).div
    (((hasDerivAt_id z).const_add b).sqrt hb.ne') (sqrt_pos.2 hb).ne'
  have hm' : HasDerivAt (fun x => (k*s.mean+x*s.empirical)/(k+x))
      (k*(s.empirical-s.mean)/(k+z)^2) z := by convert hm using 1; dsimp; ring
  have he' : HasDerivAt (fun x => amp/sqrt (b+x))
      (-(amp/sqrt (b+z))/(2*(b+z))) z := by
    convert he using 1
    dsimp
    field_simp [hk.ne', hb.ne', (sqrt_pos.2 hb).ne']
    rw [sq_sqrt hb.le]
    ring
  simpa only [sub_eq_add_neg, neg_div] using hm'.add he'

def derivativeBound (s : IndexState) (amp : ℝ) :=
  |s.empirical-s.mean|/s.precision + bonus s amp/(2*(s.precision+s.offset))

theorem index_derivative_bound (s : IndexState) (amp z : ℝ) (hp : 0 < s.precision)
    (ho : 0 ≤ s.offset) (ha : 0 ≤ amp) (hz : 0 ≤ z) :
    |deriv (index s amp) z| ≤ derivativeBound s amp := by
  rw [(index_derivative s amp z hp ho hz).deriv]
  apply (abs_sub _ _).trans
  apply add_le_add
  · rw [abs_div, abs_mul, abs_of_pos hp, abs_of_nonneg (sq_nonneg (s.precision+z))]
    calc
      _ ≤ s.precision*|s.empirical-s.mean|/s.precision^2 := by gcongr; linarith
      _ = _ := by field_simp
  · rw [abs_of_nonneg (by positivity : 0 ≤ (amp/sqrt (s.precision+s.offset+z))/(2*(s.precision+s.offset+z)))]
    unfold bonus
    apply div_le_div₀ (by positivity)
    · apply div_le_div_of_nonneg_left ha (sqrt_pos.2 (by linarith))
      exact sqrt_le_sqrt (by linarith)
    · positivity
    · linarith

variable {ι : Type*} [Fintype ι] {h : ℕ}

theorem marginal_error (q : Plan ι h) (s : ι → IndexState) (amp : ℝ)
    (hp : ∀ i, 0 < (s i).precision) (ho : ∀ i, 0 ≤ (s i).offset) (ha : 0 ≤ amp) (i : ι) :
    |marginal (fun j => index (s j) amp) q i - ((s i).mean + bonus (s i) amp)| ≤
      h * derivativeBound (s i) amp := by
  rw [← index_zero _ _ (hp i)]
  apply continuation
  · intro j
    unfold derivativeBound bonus
    have := hp j
    have := ho j
    positivity
  · intro j z hz
    exact index_derivative_bound _ _ _ (hp j) (ho j) ha hz.1

theorem bonus_bounds (n precision offset l C c : ℝ) (hn : 0 < n) (hl : 0 ≤ l)
    (hc : 0 ≤ c) (hC : 0 < C) (hlo : n ≤ precision+offset)
    (hhi : precision+offset ≤ C*n) :
    c/sqrt C*sqrt (l/n) ≤ c*sqrt l/sqrt (precision+offset) ∧
    c*sqrt l/sqrt (precision+offset) ≤ c*sqrt (l/n) := by
  rw [sqrt_div hl]
  constructor
  · calc
      _ = c*sqrt l/sqrt (C*n) := by rw [sqrt_mul hC.le]; ring
      _ ≤ _ := div_le_div_of_nonneg_left (by positivity) (sqrt_pos.2 (hn.trans_le hlo)) (sqrt_le_sqrt hhi)
  · rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_left (by positivity) (sqrt_pos.2 hn) (sqrt_le_sqrt hlo)

end
end Journal
