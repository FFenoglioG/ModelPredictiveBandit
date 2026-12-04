import Journal
import Lean.Util.CollectAxioms

/-! Audit all Journal declarations, including private helpers. Traversing the
kernel's dependency graph once keeps shared mathematical proofs inexpensive
to check. The required entry points also make an empty result file detectable. -/
open Lean in
run_cmd do
  let env ← getEnv
  let required := #[``Journal.predictive_state, ``Journal.measurable_plan,
    ``Journal.marginal_score, ``Journal.continuation, ``Journal.suboptimal_counting, ``Journal.suboptimal_counting_finite,
    ``Journal.BB.concentration, ``Journal.BB.planning_scores, ``Journal.BB.paper_regret,
    ``Journal.BB.uniform_regret, ``Journal.BB.uniform_counts, ``Journal.BB.concentration_envelope, ``Journal.BB.ratio_uniform,
    ``Journal.BB.regret_limit, ``Journal.BB.coefficient_minimum, ``Journal.BB.numerical_regret,
    ``Journal.NIG.concentration, ``Journal.NIG.scale_envelope, ``Journal.NIG.planning_scores,
    ``Journal.NIG.paper_regret, ``Journal.NIG.coefficient_infimum, ``Journal.NIG.numerical_regret,
    ``Journal.BB.gap_independent, ``Journal.NIG.gap_independent]
  for name in required do
    unless (env.find? name).any (· matches .thmInfo _) do
      throwError "Expected a proved theorem at {name}"
  let mut names := #[]
  for (name, _) in env.constants do
    if (`Journal).isPrefixOf (privateToUserName name) then
      names := names.push name
  let (_, state) := ((names.forM CollectAxioms.collect).run env).run {}
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for ax in state.axioms do
    unless allowed.contains ax do
      throwError "Unexpected axiom {ax} in the Journal development"
  logInfo m!"All 15 manuscript results checked. Audited {names.size} Journal declarations. Axioms: {state.axioms}."
