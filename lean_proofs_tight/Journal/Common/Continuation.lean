import Journal.Support.Planning

/-! Manuscript statement (lem:continuation).

\begin{lemma}[Continuation effect bounds]\label{lem:continuation}
Let $h=N-1$. Suppose that there exists a non-negative, and possibly history-dependent quantity for each arm $i$ such that
\begin{equation}
    |I_i'(k,z)| \leq d_i(k), \quad \quad z\in[0,N].
\end{equation}
Then the marginal planning score satisfies
\begin{equation}
    |W_i(k) - I_i(k,0)| \leq h d_i(k).
\end{equation}
\end{lemma}
-/

namespace Journal
open Finset
variable {ι : Type*} [Fintype ι]

/-- lem:continuation. Only allocations in the paper's interval [0,N] enter the sum. -/
theorem continuation {h : ℕ} (index : ι → ℝ → ℝ) (q : Plan ι h)
    (d : ι → ℝ) (hd : ∀ i, 0 ≤ d i)
    (hb : ∀ i z, z ∈ Set.Icc (0 : ℝ) (h + 1) → |deriv (index i) z| ≤ d i) (i : ι) :
    |marginal index q i - index i 0| ≤ h * d i := by
  simp only [marginal, add_sub_cancel_left]
  calc
    _ ≤ ∑ s, |(q.tail s).val i * deriv (index i) (q.first.val i + past q s i)| :=
      abs_sum_le_sum_abs _ _
    _ ≤ ∑ _s : Fin h, d i := by
      apply sum_le_sum
      intro s _
      rw [abs_mul, abs_of_nonneg ((q.tail s).property.1 i)]
      exact (mul_le_mul_of_nonneg_left (hb _ _ (allocation_mem q s i))
        ((q.tail s).property.1 i)).trans ((mul_le_mul_of_nonneg_right
        (weight_le_one _ _) (hd i)).trans_eq (one_mul _))
    _ = _ := by simp
end Journal
