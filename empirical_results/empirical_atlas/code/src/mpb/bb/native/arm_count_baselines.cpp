#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
double bernoulli_kl(double p, double q) {
    if (p == q) return 0.0;
    if (q == 1.0) return INFINITY;
    const double successes = p > 0.0 ? p * std::log(p / q) : 0.0;
    return successes + (1.0 - p) * (std::log1p(-p) - std::log1p(-q));
}

double kl_index(double p, double budget) {
    if (p == 1.0 || budget == 0.0) return p;
    if (p == 0.0) return -std::expm1(-budget);
    double low = p, high = 1.0;
    for (int iteration = 0; iteration < 43; ++iteration) {
        const double middle = (low + high) / 2.0;
        if (bernoulli_kl(p, middle) <= budget) low = middle;
        else high = middle;
    }
    return low;
}

double switch_index(double mean, int count, double pulls_per_arm, int threshold) {
    const double budget = std::max(0.0, std::log(pulls_per_arm / count)) / count;
    if (count <= threshold) return kl_index(mean, budget);
    return mean + std::sqrt(budget / 2.0);
}
}

extern "C" void bb_arm_count_baseline(
    int arms, int horizon, int use_switch, const uint8_t* bank, const int* order,
    int snapshots, const int* checkpoints, int* counts, double* means) {
    std::vector<int> pulls(arms), successes(arms);
    std::vector<double> indices(arms);
    const double pulls_per_arm = static_cast<double>(horizon) / arms;
    const int threshold = static_cast<int>(std::floor(std::pow(pulls_per_arm, 0.2)));
    int checkpoint = 0;
    for (int t = 0; t <= horizon; ++t) {
        if (checkpoint < snapshots && t == checkpoints[checkpoint]) {
            for (int arm = 0; arm < arms; ++arm) {
                const int offset = checkpoint * arms + arm;
                counts[offset] = pulls[arm];
                means[offset] = pulls[arm] ? static_cast<double>(successes[arm]) / pulls[arm] : 0.0;
            }
            ++checkpoint;
        }
        if (t == horizon) break;
        int arm = order[0];
        if (t < arms) {
            arm = order[t];
        } else if (use_switch) {
            for (int j = 1; j < arms; ++j) {
                const int candidate = order[j];
                if (indices[candidate] > indices[arm]) arm = candidate;
            }
        } else {
            // Any candidate with KL above its budget at the incumbent's index
            // has a smaller index, so a root solve cannot change the choice.
            const double log_clock = std::log(static_cast<double>(t));
            double best = -1.0;
            for (int j = 0; j < arms; ++j) {
                const int candidate = order[j];
                const double mean = static_cast<double>(successes[candidate]) / pulls[candidate];
                const double budget = log_clock / pulls[candidate];
                if (mean <= best && bernoulli_kl(mean, best) >= budget) continue;
                const double index = kl_index(mean, budget);
                if (index > best) {
                    best = index;
                    arm = candidate;
                }
            }
        }
        successes[arm] += bank[pulls[arm] * arms + arm];
        ++pulls[arm];
        if (use_switch) {
            const double mean = static_cast<double>(successes[arm]) / pulls[arm];
            indices[arm] = switch_index(mean, pulls[arm], pulls_per_arm, threshold);
        }
    }
}
