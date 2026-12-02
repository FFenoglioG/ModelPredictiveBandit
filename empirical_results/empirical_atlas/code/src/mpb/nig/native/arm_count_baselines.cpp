#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {
struct Moments {
    int count = 0;
    double mean = 0.0;
    double squared_deviations = 0.0;

    void update(double reward) {
        ++count;
        const double difference = reward - mean;
        mean += difference / count;
        squared_deviations += difference * (reward - mean);
    }
};

double chk_index(const Moments& data, double log_clock) {
    const double variance_mle = data.squared_deviations / data.count;
    return data.mean + std::sqrt(variance_mle * std::expm1(2.0 * log_clock / (data.count - 2)));
}

double honda_takemura_draw(const Moments& data, std::mt19937_64& rng) {
    // Algorithm 1 with alpha = -1/2, as in the paper's numerical comparison.
    const double degrees = data.count - 2;
    std::student_t_distribution<double> draw(degrees);
    const double scale = std::sqrt(data.squared_deviations / (data.count * degrees));
    return data.mean + scale * draw(rng);
}
}

extern "C" void nig_arm_count_baseline(
    int arms, int horizon, int use_ht, const double* bank, const int* order,
    uint64_t seed, int snapshots, const int* checkpoints, int* counts, double* means) {
    std::vector<Moments> moments(arms);
    std::mt19937_64 rng(seed);
    const int pulls_per_arm = use_ht ? 4 : 3;
    int checkpoint = 0;
    for (int t = 0; t <= horizon; ++t) {
        if (checkpoint < snapshots && t == checkpoints[checkpoint]) {
            for (int arm = 0; arm < arms; ++arm) {
                const int offset = checkpoint * arms + arm;
                counts[offset] = moments[arm].count;
                means[offset] = moments[arm].mean;
            }
            ++checkpoint;
        }
        if (t == horizon) break;
        int arm = order[0];
        if (t < pulls_per_arm * arms) {
            arm = order[t % arms];
        } else {
            const double log_clock = std::log(static_cast<double>(t));
            double best = -INFINITY;
            for (int j = 0; j < arms; ++j) {
                const int candidate = order[j];
                const auto& data = moments[candidate];
                const double index = use_ht ? honda_takemura_draw(data, rng) : chk_index(data, log_clock);
                if (index > best) {
                    best = index;
                    arm = candidate;
                }
            }
        }
        moments[arm].update(bank[moments[arm].count * arms + arm]);
    }
}
