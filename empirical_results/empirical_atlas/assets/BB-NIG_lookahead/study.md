# Effect of a second planning step in two-arm bandits

With N = 1, MPB chooses the arm with the higher current index. With N = 2, the choice also depends on how the first pull changes the predicted indices for the second pull. If plans starting with either arm have the same maximum value within numerical tolerance, N = 2 takes the arm that N = 1 would choose from the same observations. At the first disagreement, the plan must therefore strictly favor the other arm.

## Environments and paired simulations

We use 128 pilot replications per candidate environment to find examples where N = 2 strictly prefers a different first arm in at least eight runs and has lower mean cumulative regret across all 128. Among qualifying environments with the main study’s warm-up length, we select one per model using the largest one-sided 80% lower confidence bound on mean regret saved. In each selected environment, we then generate 4,096 new pairs of reward sequences, one sequence per arm. Both policies use the same sequences and randomized arm labels within each replication. Each policy receives the same reward on its kth pull of a given arm, even if the policies pull that arm at different times. Warm-up counts toward the 20,000 decisions.

In the Beta–Bernoulli environment, the true success probabilities are (0.8, 0.4). The priors are Beta(5.45, 18.55) and Beta(9.6, 14.4), with means of approximately 0.227 and 0.4. Both policies use 10 warm-up pulls per arm and cᵥ = 0.375. In the Gaussian environment, the true means are (0.4, −0.4) and both arms have unit variance. The NIG prior means are (−4.412, −0.4), with common parameters (κ₀, α₀, β₀) = (10, 3, 2). Both policies use 50 warm-up pulls per arm, c = 1.125, and a scale floor of 0.625.

## Cumulative regret

| Environment | Mean at N = 1 | Mean at N = 2 | Paired difference (N = 2 minus N = 1) | Simultaneous 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Beta–Bernoulli | 15.18 | 14.04 | −1.14 | [−1.35, −0.94] |
| Gaussian (NIG) | 86.39 | 83.43 | −2.96 | [−3.67, −2.25] |

Increasing the planning horizon reduces final mean cumulative regret by 7.5% in the Bernoulli example and 3.4% in the Gaussian example. By pull 500, nearly all of the Bernoulli difference has emerged (−1.12). The Gaussian difference widens from −1.88 at pull 500 to −2.96 at the final horizon. The table uses paired t intervals with a Bonferroni adjustment across the twelve confirmation comparisons. The trajectory figure uses pointwise 95% Monte Carlo intervals. In the CSV exports, “saved” and “benefit” use N = 1 minus N = 2, so positive values favor N = 2.

## When the policies first disagree

The policies select different arms at least once in 1,983 of the 4,096 Bernoulli replications and in 1,542 of the 4,096 Gaussian replications. N = 2 selects the optimal arm at the first disagreement in every one of these runs. The mean regret estimates above use all 4,096 replications in each environment.

In one Bernoulli replication, the optimal arm yields seven successes during warm-up and the inferior arm yields three, each in ten pulls. The inferior arm still has the higher index (0.4820 versus 0.4776), so N = 1 selects it. A further predicted pull of the optimal arm moves its posterior mean toward its empirical success rate of 0.7. The best plan starting with the optimal arm has value 0.9632 over both pulls, compared with 0.9615 when starting with the inferior arm. N = 2 therefore selects the optimal arm.

The prior underestimates the optimal arm in both examples. When the prior means are exchanged between arms, the final paired mean regret difference is close to zero in both environments. Across the full confirmation study, five of the twelve comparisons favor N = 2 with simultaneous intervals excluding zero.
