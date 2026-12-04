import Mathlib

/-! Compact metric measurable maximum theorem, in the form used for the finite
product of simplices. Test for a maximizer in a compact cell by comparing
continuous objective values on countable dense subsets. -/
namespace Journal
open MeasureTheory Set Metric Filter Topology TopologicalSpace
noncomputable section
open Classical
variable {Ω K : Type*} [MeasurableSpace Ω] [MetricSpace K] [CompactSpace K] [Nonempty K]
variable [MeasurableSpace K] [BorelSpace K]

private def cell : List ℕ → Set K
  | [] => univ
  | i :: l => cell l ∩ closedBall (denseSeq K i) ((1/2:ℝ)^l.length)

omit [MeasurableSpace K] [BorelSpace K] in
private lemma compact_cell (l : List ℕ) : IsCompact (cell (K:=K) l) := by
  induction l with
  | nil => exact isCompact_univ
  | cons i l ih => exact ih.inter_right isClosed_closedBall

private def maxima (f : K → ℝ) : Set K := {x | ∀ y, f y ≤ f x}

omit [CompactSpace K] [Nonempty K] [MeasurableSpace K] [BorelSpace K] in
private lemma closed_maxima {f : K → ℝ} (hf : Continuous f) : IsClosed (maxima f) := by
  simp only [maxima, setOf_forall]
  exact isClosed_iInter fun y => isClosed_le continuous_const hf

omit [MeasurableSpace K] [BorelSpace K] in
private lemma hit_measurable (f : Ω → K → ℝ) (hm : ∀ x, Measurable (f · x))
    (hc : ∀ ω, Continuous (f ω)) (S : Set K) (hS : IsCompact S) :
    MeasurableSet {ω | (S ∩ maxima (f ω)).Nonempty} := by
  by_cases hs : S.Nonempty
  · letI : Nonempty S := hs.to_subtype
    letI : CompactSpace S := isCompact_iff_compactSpace.mp hS
    -- Every value on K is bounded by the supremum of values on the cell.
    let V := fun ω => ⨆ n, f ω (denseSeq S n)
    have hV : Measurable V := Measurable.iSup fun n => hm _
    have eqSet : {ω | (S ∩ maxima (f ω)).Nonempty} =
        {ω | ∀ n : ℕ, f ω (denseSeq K n) ≤ V ω} := by
      ext ω
      obtain ⟨x,hx,H⟩ := hS.exists_isMaxOn hs (hc ω).continuousOn
      have hb : BddAbove (range (fun n => f ω (denseSeq S n))) :=
        ⟨f ω x, by rintro _ ⟨n,rfl⟩; exact H (denseSeq S n).property⟩
      have hdom (y : S) : f ω y ≤ V ω :=
        (denseRange_denseSeq S).induction_on y
          (isClosed_le ((hc ω).comp continuous_subtype_val) continuous_const) (le_ciSup hb)
      have hVx : V ω ≤ f ω x := ciSup_le fun n => H (denseSeq S n).property
      constructor
      · rintro ⟨y,hy,hymax⟩ n
        exact (hymax _).trans (hdom ⟨y,hy⟩)
      · intro hall
        refine ⟨x,hx,fun y => ?_⟩
        exact (denseRange_denseSeq K).induction_on y (isClosed_le (hc ω) continuous_const)
          (fun n => (hall n).trans hVx)
    rw [eqSet, setOf_forall]
    exact MeasurableSet.iInter fun n => measurableSet_le (hm _) hV
  · simp [Set.not_nonempty_iff_eq_empty.mp hs]

local instance : MeasurableSpace (List ℕ) := ⊤
local instance : MeasurableSingletonClass (List ℕ) := ⟨fun _ => trivial⟩

theorem measurable_maximum (f : Ω → K → ℝ) (hm : ∀ x, Measurable (f · x))
    (hc : ∀ ω, Continuous (f ω)) :
    ∃ choice : Ω → K, Measurable choice ∧ ∀ ω, choice ω ∈ maxima (f ω) := by
  let hit (ω : Ω) (l : List ℕ) := (cell l ∩ maxima (f ω)).Nonempty
  have measurable_hit (l) : MeasurableSet {ω | hit ω l} :=
    hit_measurable f hm hc _ (compact_cell l)
  have extend (ω) (l) : ∃ i : ℕ, ¬hit ω l ∨ hit ω (i::l) := by
    by_cases H : hit ω l
    · obtain ⟨x,hx,hmax⟩ := H
      obtain ⟨i,hi⟩ := Metric.denseRange_iff.mp (denseRange_denseSeq K) x ((1/2:ℝ)^l.length) (by positivity)
      exact ⟨i,Or.inr ⟨x, ⟨hx,by simpa [Metric.mem_closedBall, dist_comm] using hi.le⟩, hmax⟩⟩
    · exact ⟨0,Or.inl H⟩
  let next (ω) (l) := Nat.find (extend ω l)
  have mn (l) : Measurable (next · l) := measurable_find (fun ω => extend ω l)
    (fun i => (measurable_hit l).compl.union (measurable_hit (i::l)))
  let path (ω : Ω) : ℕ → List ℕ := Nat.rec [] (fun _ l => next ω l :: l)
  have mpath (n) : Measurable (fun ω => path ω n) := by
    induction n with
    | zero => exact measurable_const
    | succ n ih =>
      apply (measurable_from_prod_countable_left (f := fun z : Ω × List ℕ => next z.1 z.2 :: z.2) ?_).comp (measurable_id.prodMk ih)
      exact fun l => (measurable_of_countable (f := fun i : ℕ => i::l)).comp (mn l)
  have len (ω : Ω) (n) : (path ω n).length = n := by
    induction n with
    | zero => rfl
    | succ n ih => exact congrArg Nat.succ ih
  have valid (ω : Ω) (n) : hit ω (path ω n) := by
    induction n with
    | zero =>
      obtain ⟨x,_,H⟩ := isCompact_univ.exists_isMaxOn univ_nonempty (hc ω).continuousOn
      exact ⟨x,mem_univ _, fun y => H (mem_univ y)⟩
    | succ n ih => exact (Nat.find_spec (extend ω (path ω n))).resolve_left (not_not.mpr ih)
  have existsChoice (ω : Ω) : ∃ x, ∀ n, x ∈ cell (path ω n) ∩ maxima (f ω) := by
    let S (n : ℕ) := cell (path ω n) ∩ maxima (f ω)
    have nest : ∀ n, S (n+1) ⊆ S n := fun _ _ H => ⟨H.1.1,H.2⟩
    obtain ⟨x,H⟩ := IsCompact.nonempty_iInter_of_sequence_nonempty_isCompact_isClosed S nest (valid ω)
      ((compact_cell _).inter_right (closed_maxima (hc ω))) (fun n => (compact_cell _).isClosed.inter (closed_maxima (hc ω)))
    exact ⟨x,mem_iInter.mp H⟩
  choose choice inCell using existsChoice
  let center (n : ℕ) (ω : Ω) := denseSeq K (next ω (path ω n))
  have mcenter (n) : Measurable (center n) :=
    (measurable_of_countable (f:=denseSeq K)).comp
      ((measurable_from_prod_countable_left (f := fun z : Ω × List ℕ => next z.1 z.2) mn).comp
        (measurable_id.prodMk (mpath n)))
  refine ⟨choice, measurable_of_tendsto_metrizable mcenter (tendsto_pi_nhds.mpr ?_), fun ω => (inCell ω 0).2⟩
  intro ω
  apply tendsto_iff_dist_tendsto_zero.mpr
  apply squeeze_zero (fun _ => dist_nonneg) _ (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num))
  intro n
  have H := (inCell ω (n+1)).1.2
  change dist (choice ω) (center n ω) ≤ (1/2:ℝ)^(path ω n).length at H
  rwa [dist_comm, len] at H
end
end Journal
