import Journal.Support.Planning

/-! Manuscript statement (lem:marginal_score).

\begin{lemma}[Marginal planning score characterization]\label{lem:marginal_score}
    Let $q^\star$ be an optimal allocation sequence for \eqref{eq:mpb_optimization}, and define
    \begin{equation}
        S(k) = \{i:q_i^\star(k) >0\}.
    \end{equation}
    Then there exists marginal planning scores $W_i(k)$ such that
    \begin{equation}
        i\in S(k) \quad\Longrightarrow\quad W_i(k)=\max_{j\in\mathcal A}W_j(k).
    \end{equation}
    As a consequence, every arm selected by the MPB execution rule maximizes its marginal planning score.
\end{lemma}
-/

namespace Journal
open Finset
noncomputable section
variable {ι : Type*} [Fintype ι] {h : ℕ}

/-- The derivative along an arbitrary first-stage direction. In particular
the coordinate directions give the partial derivatives in eq:plan_score. -/
theorem first_direction (index : ι → ℝ → ℝ) (q : Plan ι h) (v : ι → ℝ)
    (hd : ∀ i z, z ∈ Set.Icc (0 : ℝ) (h+1) → DifferentiableAt ℝ (index i) z) :
    HasDerivAt (fun e : ℝ => objectiveAt index q (fun i => q.first.val i + e * v i))
      (∑ i, v i * marginal index q i) 0 := by
  have hx (i : ι) : HasDerivAt (fun e : ℝ => q.first.val i + e*v i) (v i) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (v i)).const_add (q.first.val i)
  have ht (s : Fin h) (i : ι) : HasDerivAt
      (fun e : ℝ => (q.tail s).val i * index i (q.first.val i + e*v i + past q s i))
      ((q.tail s).val i * (deriv (index i) (q.first.val i + past q s i) * v i)) 0 := by
    have H := (hd i _ (allocation_mem q s i)).hasDerivAt
    have H' : HasDerivAt (index i) (deriv (index i) (q.first.val i + past q s i)) (q.first.val i + 0*v i + past q s i) := by simpa using H
    exact (H'.comp 0 ((hx i).add_const (past q s i))).const_mul _
  have H := (HasDerivAt.fun_sum (u := univ) (fun i _ => (hx i).mul_const (index i 0))).add
    (HasDerivAt.fun_sum (u := univ) (fun s _ => HasDerivAt.fun_sum (u := univ) (fun i _ => ht s i)))
  convert H using 1
  simp only [marginal, mul_add, mul_sum, sum_add_distrib]
  rw [sum_comm (s := (univ : Finset ι)) (t := (univ : Finset (Fin h)))]
  congr 1
  apply sum_congr rfl
  intro s _
  apply sum_congr rfl
  intro i _
  ring

/-- lem:marginal_score, including the consequence for an arm tied for largest weight. -/
theorem marginal_score (index : ι → ℝ → ℝ) (q : Plan ι h) (ho : Optimal index q)
    (hd : ∀ i z, z ∈ Set.Icc (0 : ℝ) (h+1) → DifferentiableAt ℝ (index i) z) :
    (∀ i, 0 < q.first.val i → ∀ j, marginal index q j ≤ marginal index q i) ∧
    (∀ i, (∀ j, q.first.val j ≤ q.first.val i) → ∀ j, marginal index q j ≤ marginal index q i) := by
  classical
  suffices H : ∀ i, 0 < q.first.val i → ∀ j, marginal index q j ≤ marginal index q i by
    refine ⟨H, fun i hi => H i ?_⟩
    by_contra! hz
    have : ∀ j, q.first.val j = 0 := fun j => le_antisymm ((hi j).trans hz) (q.first.property.1 j)
    simpa [this] using q.first.property.2
  intro i hi j
  let v : ι → ℝ := fun l => (if l = j then 1 else 0) - (if l = i then 1 else 0)
  let x (e : ℝ) (l : ι) := q.first.val l + e * v l
  have feasible (e : ℝ) (he : e ∈ Set.Icc 0 (q.first.val i)) : x e ∈ stdSimplex ℝ ι := by
    constructor
    · intro l
      by_cases hj : l = j
      · subst l
        by_cases hij : j = i
        · simpa [x, v, hij] using q.first.property.1 i
        · simpa [x, v, hij] using add_nonneg (q.first.property.1 j) he.1
      · by_cases hi' : l = i
        · subst l
          simp [x, v, hj]
          linarith [he.2]
        · simpa [x, v, hj, hi'] using q.first.property.1 l
    · simp [x, v, mul_sub, mul_ite, sum_add_distrib, sum_sub_distrib, q.first.property.2]
  have hmax : IsMaxOn (fun e => objectiveAt index q (x e)) (Set.Icc 0 (q.first.val i)) 0 := by
    intro e he
    simpa [x, objectiveAt] using ho ⟨⟨x e, feasible e he⟩, q.tail⟩
  have ht : q.first.val i ∈ posTangentConeAt (Set.Icc 0 (q.first.val i)) 0 :=
    mem_posTangentConeAt_of_segment_subset ((convex_Icc ..).segment_subset
      (show 0 ∈ Set.Icc 0 (q.first.val i) from ⟨le_rfl,hi.le⟩) (by simpa using (show q.first.val i ∈ Set.Icc 0 (q.first.val i) from ⟨hi.le, le_rfl⟩)))
  have hn := hmax.localize.hasFDerivWithinAt_nonpos (first_direction index q v hd).hasFDerivAt.hasFDerivWithinAt ht
  change q.first.val i * (∑ l, v l * marginal index q l) ≤ 0 at hn
  simp [v, sub_mul, ite_mul, sum_sub_distrib] at hn
  nlinarith
end
end Journal
