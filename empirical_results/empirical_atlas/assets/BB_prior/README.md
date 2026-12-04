# Recovery under a misleading Bernoulli prior

Bound-selected MPB uses the smallest coefficient covered by the BB theorem, 1/√2. Calibrated MPB uses 0.375. Both use a fully relaxed two-stage plan and ten warm-up pulls per arm. Beta Thompson sampling starts from its prior. The true means are (0.6, 0.5). All three policies share the same arm-label permutation and per-arm reward sequences within a replication.

In the screen, mass 75 gave the largest number of initially failed bound-selected runs that recovered at 200,000 decisions with prior means (0.2, 0.5): 63 of 120 initial failures in 128 trials. The paper figure uses an independent set of 256 paired runs at this mass. The left panel shows final regret across all runs. The right panel follows only the runs that had selected the optimal arm on at most 10% of their final 2,000 pulls at 20,000 decisions. Recovery at a checkpoint requires at least 90% optimal selections in its final tenth.

| Policy | Initial failures | Recovered at 100,000 | Recovered at 200,000 | Mean final regret at 200,000 |
| --- | ---: | ---: | ---: | ---: |
| Bound-selected MPB | 243 | 75 | 131 (53.9%) | 12,924.9 |
| Calibrated MPB | 256 | 0 | 0 | 19,999.0 |
| TS | 256 | 0 | 0 | 20,000.0 |

With correctly centered priors at the same mass, mean final regrets were 44.8, 8.7 and 23.1 in the same policy order. Additional exploration cost regret when learning was straightforward. With a strongly underestimated optimal arm, it allowed some initially failed runs to return to predominantly optimal decisions. In the paper's separate extreme NIG condition, bound-selected MPB had no observed late failures. The NIG endpoint measures failure at 20,000 decisions.

## Reproduction

Unzip the reproduction archive. From the extracted directory, run the following on macOS with clang++, Python, NumPy and Matplotlib installed.

```sh
python3 run_recovery.py --output results
python3 plot_recovery.py --results results
```

To redraw only the paper figure, put the downloaded confirmation-replicates.csv in the results directory and run the second command. The simulator writes the screen, confirmation and summary CSV files. The plot displays checkpoints 20,000, 100,000 and 200,000. The CSVs additionally retain 50,000 and 150,000.

The raw policy IDs theorem, calibrated and TS correspond to the three table rows. Each row of the replicate files describes one policy and checkpoint on one seed. Replications are paired within a condition and repeated checkpoints belong to the same trajectory. The summary records recovered counts among the initially failed runs separately from late failures across all runs.
