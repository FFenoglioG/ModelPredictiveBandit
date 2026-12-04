import Journal.Support.MeasurableMaximum
import Journal.Support.Indices

/-! Manuscript statement (prop:measurable_plan).

\begin{proposition}[Existence and measurable selection]\label{prop:measurable_plan}
    The MPB optimization problem \eqref{eq:mpb_optimization} attains a finite maximum at every admissible history and admits a measurable exact maximizing plan. Uniform selection from $\mathcal{B}(k)$ provides a well-defined, non-anticipating action-selection rule.
\end{proposition}
-/

namespace Journal
open MeasureTheory Finset Set
noncomputable section
open Classical
variable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι] [Nonempty ι]

def leaders (x : Allocation ι) : Finset ι :=
  univ.filter (fun i => ∀ j, x.val j ≤ x.val i)

def tieProbability (x : Allocation ι) (i : ι) : ℝ :=
  if i ∈ leaders x then 1/(leaders x).card else 0

private lemma leaders_nonempty (x : Allocation ι) : (leaders x).Nonempty := by
  obtain ⟨i,_,H⟩ := exists_max_image univ x.val univ_nonempty
  exact ⟨i,by simp [leaders,H]⟩

private lemma tie_sum (x : Allocation ι) : ∑ i, tieProbability x i = 1 := by
  have H := (card_pos.mpr (leaders_nonempty x)).ne'
  simp [tieProbability, sum_ite_mem, H]

omit [Nonempty ι] in
private lemma tie_measurable (x : Ω → Allocation ι) (hx : Measurable x) (i : ι) :
    Measurable (fun ω => tieProbability (x ω) i) := by
  have coord (j : ι) : Measurable (fun ω => (x ω).val j) := (measurable_pi_apply j).comp (measurable_subtype_coe.comp hx)
  have event (j : ι) : MeasurableSet {ω | j ∈ leaders (x ω)} := by
    simp only [leaders,mem_filter,Finset.mem_univ,true_and, setOf_forall]
    exact MeasurableSet.iInter fun k => measurableSet_le (coord k) (coord j)
  have count : Measurable (fun ω => ((leaders (x ω)).card : ℝ)) := by
    have H (ω : Ω) : ((leaders (x ω)).card : ℝ) = ∑ j : ι, if j ∈ leaders (x ω) then (1:ℝ) else 0 := by simp
    simp_rw [H]
    exact Finset.measurable_sum _ fun j _ => measurable_const.ite (event j) measurable_const
  exact (measurable_const.div count).ite (event i) measurable_const

/-- The selected full plan and its conditional action probabilities. -/
def HasMeasurablePlan (index : Ω → ι → ℝ → ℝ) (h : ℕ) : Prop :=
    ∃ (q : Ω → Plan ι h) (p : Ω → ι → ℝ),
      (∀ ω, Optimal (index ω) (q ω)) ∧
      Measurable (fun ω => (q ω).first) ∧ (∀ t, Measurable (fun ω => (q ω).tail t)) ∧
      (∀ i, Measurable (fun ω => p ω i)) ∧ (∀ ω i, 0 ≤ p ω i) ∧
      (∀ ω, ∑ i, p ω i = 1) ∧ ∀ ω i, p ω i = tieProbability (q ω).first i

/-- prop:measurable_plan. Ω is the predecision history space. The second
output is a measurable probability vector conditional on that history.
Its entries are precisely the uniform probabilities in eq:arm_select. -/
theorem measurable_plan (index : Ω → ι → ℝ → ℝ) (h : ℕ)
    (hm : ∀ i z, Measurable (fun ω => index ω i z))
    (hc : ∀ ω i, ContinuousOn (index ω i) (Ici 0)) :
    HasMeasurablePlan index h := by
  let K := Allocation ι × (Fin h → Allocation ι)
  let plan (x : K) : Plan ι h := ⟨x.1,x.2⟩
  let F (ω : Ω) (x : K) := objectiveAt (index ω) (plan x) x.1.val
  have hmF (x : K) : Measurable (F · x) := by
    unfold F objectiveAt
    fun_prop (disch := assumption)
  have hcF (ω : Ω) : Continuous (F ω) := by
    apply Continuous.add
    · apply continuous_finset_sum
      intro i _
      exact ((continuous_apply i).comp (continuous_subtype_val.comp continuous_fst)).mul continuous_const
    · apply continuous_finset_sum
      intro t _
      apply continuous_finset_sum
      intro i _
      have first : Continuous (fun x : K => x.1.val i) := (continuous_apply i).comp (continuous_subtype_val.comp continuous_fst)
      have tail (s : Fin h) : Continuous (fun x : K => (x.2 s).val i) :=
        (continuous_apply i).comp (continuous_subtype_val.comp ((continuous_apply s).comp continuous_snd))
      apply (tail t).mul
      apply (hc ω i).comp_continuous
      · exact first.add (continuous_finset_sum _ (fun s _ => tail s))
      · intro x
        exact (allocation_mem (plan x) t i).1
  obtain ⟨arg,ha,hmax⟩ := measurable_maximum F hmF hcF
  let q := fun ω => plan (arg ω)
  have hf : Measurable (fun ω => (q ω).first) := measurable_fst.comp ha
  refine ⟨q,fun ω => tieProbability (q ω).first, ?_,hf,
    fun t => (measurable_pi_apply t).comp (measurable_snd.comp ha),fun i => tie_measurable _ hf i,
    fun ω i => ?_,fun ω => tie_sum _,fun _ _ => rfl⟩
  · intro ω r
    exact hmax ω (r.first,r.tail)
  · dsimp only
    unfold tieProbability
    split <;> positivity

/-- Apply the selection proposition to the rational posterior mean and the
square-root bonus shared by BB and NIG on their current sufficient statistics. -/
theorem measurable_index_plan (s : Ω → ι → IndexState) (amp : Ω → ℝ) (h : ℕ)
    (hp : ∀ ω i, 0 < (s ω i).precision) (hoff : ∀ ω i, 0 ≤ (s ω i).offset)
    (mp : ∀ i, Measurable (fun ω => (s ω i).precision))
    (mm : ∀ i, Measurable (fun ω => (s ω i).mean))
    (mr : ∀ i, Measurable (fun ω => (s ω i).empirical))
    (mo : ∀ i, Measurable (fun ω => (s ω i).offset)) (ma : Measurable amp) :
    HasMeasurablePlan (fun ω i => index (s ω i) (amp ω)) h := by
  apply measurable_plan
  · intro i z
    unfold index
    fun_prop (disch := assumption)
  · intro ω i z hz
    exact (index_derivative _ _ _ (hp ω i) (hoff ω i) hz).continuousAt.continuousWithinAt

namespace NIG
private theorem leader_exists (m s : ι → ℝ) :
    ∃ i ∈ univ.filter (fun k => ∀ j, m j ≤ m k),
      ∀ j ∈ univ.filter (fun k => ∀ l, m l ≤ m k), s j ≤ s i := by
  apply Finset.exists_max_image
  obtain ⟨i,_,H⟩ := exists_max_image univ m univ_nonempty
  exact ⟨i,by simp [H]⟩

/-- At tied posterior means the paper takes the largest estimated scale.
Any residual tie produces exactly the same numerical Z. -/
def leader (m s : ι → ℝ) : ι := Classical.choose (leader_exists m s)

/-- The scale used on a posterior-mean tie is a measurable function of
the posterior means and scales. Residual ties give the same value. -/
theorem measurable_leader_scale (m s : Ω → ι → ℝ) (floor : ℝ)
    (hm : ∀ i, Measurable (m · i)) (hs : ∀ i, Measurable (s · i)) :
    Measurable (fun ω => max floor (s ω (leader (m ω) (s ω)))) := by
  let tied (ω : Ω) (i : ι) := ∀ j, m ω j ≤ m ω i
  have event (i : ι) : MeasurableSet {ω | tied ω i} := by
    simp only [tied, setOf_forall]
    exact MeasurableSet.iInter fun j => measurableSet_le (hm j) (hm i)
  let v (i : ι) (ω : Ω) := if tied ω i then max floor (s ω i) else floor
  have meas : Measurable (univ.sup' univ_nonempty v) :=
    Finset.measurable_sup' univ_nonempty fun i _ =>
      (measurable_const.max (hs i)).ite (event i) measurable_const
  convert meas using 1
  funext ω
  rw [Finset.sup'_apply]
  let i := leader (m ω) (s ω)
  have spec : i ∈ univ.filter (tied ω) ∧ ∀ j ∈ univ.filter (tied ω), s ω j ≤ s ω i := by
    exact Classical.choose_spec (leader_exists (m ω) (s ω))
  have tie := (mem_filter.mp spec.1).2
  apply le_antisymm
  · have H := le_sup' (s := univ) (f := fun j => v j ω) (mem_univ i)
    simpa [v,tie,i] using H
  · apply sup'_le
    intro j _
    by_cases hj : tied ω j
    · simpa only [v, if_pos hj] using max_le_max_left floor (spec.2 j (mem_filter.mpr ⟨mem_univ j,hj⟩))
    · simpa only [v, if_neg hj] using le_max_left floor (s ω i)
end NIG
end
end Journal
