import Mathlib

/-! Manuscript statement (lem:predictive_state).

\begin{lemma}[Predictive-state identities]\label{lem:predictive_state}
For a fixed decision step $k$, successive predictive updates using the empirical reward estimate $\hat{r}(k)$ are equivalent to a single update with cumulative allocation weight $z$.
\end{lemma}
-/

namespace Journal
@[ext] structure BetaState where
  α : ℝ
  β : ℝ

@[ext] structure GaussianState where
  κ : ℝ
  m : ℝ
  α : ℝ
  β : ℝ

def BetaState.update (s : BetaState) (r z : ℝ) : BetaState :=
  ⟨s.α + z*r, s.β + z*(1-r)⟩

noncomputable def GaussianState.update (s : GaussianState) (r z : ℝ) : GaussianState :=
  ⟨s.κ + z, (s.κ*s.m + z*r)/(s.κ+z), s.α + z/2,
    s.β + s.κ*z*(r-s.m)^2/(2*(s.κ+z))⟩

private lemma beta_add (s : BetaState) (r u v : ℝ) :
    (s.update r u).update r v = s.update r (u+v) := by
  ext <;> simp [BetaState.update] <;> ring

private lemma gaussian_add (s : GaussianState) (r u v : ℝ)
    (hk : 0 < s.κ) (hu : 0 ≤ u) (hv : 0 ≤ v) :
    (s.update r u).update r v = s.update r (u+v) := by
  have h₁ : s.κ+u ≠ 0 := by linarith
  have h₂ : s.κ+u+v ≠ 0 := by linarith
  ext <;> simp only [GaussianState.update, ← add_assoc] <;> field_simp <;> ring

/-- lem:predictive_state. Both closed-form posterior updates compose for any
finite sequence of nonnegative allocations at the same empirical reward. -/
theorem predictive_state (b : BetaState) (g : GaussianState) (r : ℝ)
    (hk : 0 < g.κ) (weights : List ℝ) (hw : ∀ w ∈ weights, 0 ≤ w) :
    weights.foldl (fun s z => s.update r z) b = b.update r weights.sum ∧
    weights.foldl (fun s z => s.update r z) g = g.update r weights.sum := by
  induction weights generalizing b g with
  | nil =>
    constructor
    · ext <;> simp [BetaState.update]
    · ext <;> simp [GaussianState.update, ne_of_gt hk]
  | cons w ws ih =>
    have hw' := hw w (by simp)
    have hws : ∀ v ∈ ws, 0 ≤ v := fun v hv => hw v (by simp [hv])
    have hk' : 0 < (g.update r w).κ := add_pos_of_pos_of_nonneg hk hw'
    obtain ⟨hb, hg⟩ := ih (b.update r w) (g.update r w) hk' hws
    exact ⟨hb.trans (beta_add ..), hg.trans (gaussian_add _ _ _ _ hk hw' (List.sum_nonneg hws))⟩
end Journal
