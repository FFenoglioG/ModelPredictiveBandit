# The journal proof in Lean

[Journal.lean](Journal.lean) lists the paper’s 15 active, named results in manuscript order. Open the corresponding file to read the LaTeX statement followed by its Lean formulation and proof. The two gap-independent bounds share a file because they form one corollary in the paper. All declaration names below are in the `Journal` namespace.

| Paper result | Lean file | Main declarations |
| --- | --- | --- |
| Beta–Bernoulli regret | [BB/Regret](Journal/BB/Regret.lean) | `BB.paper_regret` |
| Infimum of the BB coefficient | [BB/CoefficientInfimum](Journal/BB/CoefficientInfimum.lean) | `BB.coefficient_infimum`, `BB.numerical_regret` |
| Normal–Inverse–Gamma regret | [NIG/Regret](Journal/NIG/Regret.lean) | `NIG.paper_regret` |
| Infimum of the NIG coefficient | [NIG/CoefficientInfimum](Journal/NIG/CoefficientInfimum.lean) | `NIG.coefficient_infimum`, `NIG.numerical_regret` |
| Gap-independent regret | [GapIndependent](Journal/GapIndependent.lean) | `BB.gap_independent`, `NIG.gap_independent` |
| Predictive-state identities | [Common/PredictiveState](Journal/Common/PredictiveState.lean) | `predictive_state` |
| Existence and measurable selection | [Common/MeasurablePlan](Journal/Common/MeasurablePlan.lean) | `measurable_plan` |
| Marginal planning score characterization | [Common/MarginalScore](Journal/Common/MarginalScore.lean) | `marginal_score` |
| Continuation effect bounds | [Common/Continuation](Journal/Common/Continuation.lean) | `continuation` |
| Suboptimal arm counting | [Common/SuboptimalCounting](Journal/Common/SuboptimalCounting.lean) | `suboptimal_counting` |
| Uniform BB concentration | [BB/Concentration](Journal/BB/Concentration.lean) | `BB.concentration` |
| BB planning score bounds | [BB/PlanningScores](Journal/BB/PlanningScores.lean) | `BB.planning_scores` |
| Uniform Gaussian concentration | [NIG/Concentration](Journal/NIG/Concentration.lean) | `NIG.concentration` |
| Gaussian scale envelope | [NIG/ScaleEnvelope](Journal/NIG/ScaleEnvelope.lean) | `NIG.scale_envelope` |
| NIG planning score bounds | [NIG/PlanningScores](Journal/NIG/PlanningScores.lean) | `NIG.planning_scores` |

## Reading the statements

- A plan contains one first-stage allocation and `h = N − 1` later allocations. Each allocation belongs to the unit simplex. The cumulative allocation therefore stays in the paper’s interval `[0,N]` when applying the continuation lemma.
- The measurable-selection proposition supplies a full maximizing plan and uniform probabilities on the arms tied for the largest first allocation. [Execution](Journal/Support/Execution.lean) states the sampling rule conditional on the observed history. Both main regret theorems quantify over every execution satisfying that rule.
- The two `paper_regret` declarations use the actual largest prior mass and, for NIG, the largest standard deviation and prior-bias product. They cover every calendar horizon, including a partial warm-up. In the counting arguments, `n` counts decisions after warm-up, so `T = MG + n`. The finite sums can run over all arms because an optimal arm contributes zero to both sums under Lean’s real-division convention.
- Each coefficient corollary proves strict nonattainment and gives admissible finite tuning within every positive ε of the infimum. The NIG coefficient is the expectation of the square of the random score bound. The gap-independent corollary gives explicit constants uniform in the gaps, arm count, and horizon under the stated class bounds.
- The Gaussian scale envelope is a real random variable. The simultaneous upper bound over all arms and all positive observation prefixes holds **almost surely**. This qualification matters on exceptional paths with unbounded prefix scales. Its fourth-moment bound suffices for the paper’s expected-regret argument.

[Support](Journal/Support) contains the definitions and proofs shared across results, including the measurable maximum theorem, finite-simplex calculus, observation histories, failure-probability sums, and Gaussian prefix estimates.

## Build and audit

From this directory, with Lean managed by elan, run

```sh
lake build
lake env lean Audit.lean
```

The package pins Lean 4.29.1 and the Mathlib revision in [lake-manifest.json](lake-manifest.json). Its sources import only Mathlib and this package’s own modules. [Audit.lean](Audit.lean) checks that the result declarations exist and traverses the kernel dependencies of the package, including private helpers. It allows only Lean’s standard axioms of propositional extensionality, classical choice, and quotient soundness.

Manuscript source used for this correspondence: `template_paper.tex`, SHA-256 `00876f6cd81ddc4cac8721a6ac24a7b0753d9c92dd3455a0a8d4c064e8c496e7`.
