// This file compared to the python one is the reason I don't use C++ when I can help it.

#include <vector>
#include <algorithm>
#include <random>
#include <stdexcept>

class EpsilonGreedyAgent {
    public:
        EpsilonGreedyAgent(int k, double epsilon, double q_init=0.0)
            : k(k), epsilon(epsilon), Q(k, q_init), N(k, 0)
        {
            if (k <= 0){throw std::invalid_argument("k must be positive");}
            if (epsilon < 0.0 || epsilon > 1.0){throw std::invalid_argument("epsilon must be in [0,1]");}
        }
        int select_action(std::mt19937& rng){
            std::uniform_real_distribution<double> prob(0.0, 1.0);
            // Exploration
            if (prob(rng) < epsilon) {
                std::uniform_real_distribution<int> action_dist(0, k-1);
                return action_dist(rng);
            }
            // Exploitation
            double max_q = *std::max_element(Q.begin(), Q.end());
            std::vector<int> candidates;
            for (int a=0; a<k; ++a) {
                if (Q[a] == max_q) {
                    candidates.push_back(a);
                }
            }
            std::uniform_int_distribution<int> candidate_dist(
                0, static_cast<int>(candidates.size()) - 1
            );

            return candidates[candidate_dist(rng)];        
        }

        void update(int action, double reward) {
            if (action < 0 || action >= k) {
                throw std::out_of_range("Invalid action");
            }
            N[action]++;
            double step_size = 1.0 / N[action];
            Q[action] += step_size * (reward - Q[action]);
        }
    private:
        int k;
        double epsilon;

        std::vector<double> Q;
        std::vector<int> N;
};