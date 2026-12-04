# The journal proof in Lean

[Journal.lean](Journal.lean) imports the 15 named results in [the revised manuscript](../output/template_paper-2.tex). The two gap-independent bounds form one corollary in the paper. All declarations below are in the `Journal` namespace.

| Paper result | Lean file | Main declarations |
| --- | --- | --- |
| Beta–Bernoulli regret | [BB/Regret](Journal/BB/Regret.lean) | `BB.paper_regret`, `BB.uniform_regret` |
| Exact BB regret limit and minimum coefficient | [BB/Asymptotic](Journal/BB/Asymptotic.lean), [BB/CoefficientMinimum](Journal/BB/CoefficientMinimum.lean) | `BB.regret_limit`, `BB.coefficient_minimum`, `BB.numerical_regret` |
| Normal–Inverse–Gamma regret | [NIG/Regret](Journal/NIG/Regret.lean) | `NIG.paper_regret` |
| Infimum of the NIG coefficient | [NIG/CoefficientInfimum](Journal/NIG/CoefficientInfimum.lean) | `NIG.coefficient_infimum`, `NIG.numerical_regret` |
| Gap-independent regret | [GapIndependent](Journal/GapIndependent.lean) | `BB.gap_independent`, `NIG.gap_independent` |
| Predictive-state identities | [Common/PredictiveState](Journal/Common/PredictiveState.lean) | `predictive_state` |
| Existence and measurable selection | [Common/MeasurablePlan](Journal/Common/MeasurablePlan.lean) | `measurable_plan` |
| Marginal planning score characterization | [Common/MarginalScore](Journal/Common/MarginalScore.lean) | `marginal_score` |
| Continuation effect bounds | [Common/Continuation](Journal/Common/Continuation.lean) | `continuation` |
| Suboptimal arm counting | [Common/SuboptimalCounting](Journal/Common/SuboptimalCounting.lean) | `suboptimal_counting_finite`, `suboptimal_counting` |
| BB planning score bounds | [BB/PlanningScores](Journal/BB/PlanningScores.lean) | `BB.planning_scores` |
| Concentration of the optimal-arm BB score | [BB/ScoreConcentration](Journal/BB/ScoreConcentration.lean) | `BB.concentration`, `BB.concentration_envelope` |
| Uniform Gaussian concentration | [NIG/Concentration](Journal/NIG/Concentration.lean) | `NIG.concentration` |
| Gaussian scale envelope | [NIG/ScaleEnvelope](Journal/NIG/ScaleEnvelope.lean) | `NIG.scale_envelope` |
| NIG planning score bounds | [NIG/PlanningScores](Journal/NIG/PlanningScores.lean) | `NIG.planning_scores` |

## Reading the statements

- A plan contains one first-stage allocation and `h = N − 1` later allocations. Each allocation belongs to the unit simplex. The cumulative allocation therefore stays in the paper’s interval `[0,N]` when applying the continuation lemma.
- The measurable-selection proposition supplies a full maximizing plan and uniform probabilities on the arms tied for the largest first allocation. [Execution](Journal/Support/Execution.lean) states the sampling rule conditional on the observed history. Both main regret theorems quantify over every execution satisfying that rule.
- For BB, `h = N − 1`, `G > h/2`, and `c ≥ 1/√2`. For every `K > c²`, `BB.paper_regret` gives a finite additive constant and covers every calendar horizon. At the endpoint the constant may depend on the arm means. Above it, `BB.uniform_regret` chooses the constant before the arm count, means, priors subject to a common mass bound, and execution.
- [Peeling](Journal/BB/Peeling.lean) proves the adaptive-prefix estimate from fixed-count Hoeffding bounds. It uses a geometric grid and controls the increments within each block. [Counting](Journal/BB/Counting.lean) charges a high empirical mean at a given count at most once.
- `BB.regret_limit` gives the equality for expected regret divided by log T. The lower bound compares marginal scores at the last selection of a frequently played arm. The minimum multiplier ½ is attained. For a finite-time bound at ½ + ε with a uniform additive constant, `BB.numerical_regret` uses strictly supercritical tuning.
- The NIG coefficient is the expectation of the square of a random score bound. Its infimum is approached by finite tuning. Both model-specific gap-independent theorems use constants uniform in the gaps, arm count, and horizon under their respective class assumptions.
- `regret` uses `n` post-warm-up decisions with `T = MG + n`. `calendarRegret` also covers horizons within warm-up. All-arm reciprocal sums use Lean’s convention `1 / 0 = 0` for optimal arms.
- The Gaussian scale envelope is a real random variable. The simultaneous upper bound over all arms and all positive observation prefixes holds **almost surely**. This qualification matters on exceptional paths with unbounded prefix scales. Its fourth-moment bound suffices for the paper’s expected-regret argument.

[Support](Journal/Support) contains the definitions and proofs shared across results, including the measurable maximum theorem, finite-simplex calculus, observation histories, failure-probability sums, and Gaussian prefix estimates.

## Build and audit

From this directory, with Lean managed by elan, run

```sh
lake build
lake env lean Audit.lean
```

The package pins Lean 4.29.1 and the Mathlib revision in [lake-manifest.json](lake-manifest.json). Its sources import only Mathlib and this package’s own modules. [Audit.lean](Audit.lean) checks that the result declarations exist and traverses the kernel dependencies of the package, including private helpers. It allows only Lean’s standard axioms of propositional extensionality, classical choice, and quotient soundness.

Manuscript SHA-256 for `template_paper-2.tex` is `2d0f9be609b8e26161cd114d78bcc1f6004320743d625e01ead540b4bb45b85f`.
