#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <torch/script.h>

#include "auction.hpp"
#include "features.hpp"

namespace sakuradou {

struct PolicyEvaluation {
  std::vector<float> q;
  float win_probability = 0.5f; // sigmoid(probability head logit), actor's team
};

// Loads the three position-specific TorchScript Actors exported by Python.
// All inference inside the C++ engine goes through this bundle.
class PolicyBundle {
 public:
  PolicyBundle(const std::string& bundle_dir, int action_count, int threads);
  PolicyBundle(const PolicyBundle&) = delete;
  PolicyBundle& operator=(const PolicyBundle&) = delete;

  // Returns Q(s, .) for every canonical action for the given position.
  std::vector<float> q_values(int position, const std::vector<float>& rank,
                              const std::vector<float>& global);
  PolicyEvaluation evaluate_play(int position, const std::vector<float>& rank,
                                 const std::vector<float>& global);
  std::vector<float> bid_q_values(const std::vector<float>& rank,
                                  const std::vector<float>& global);
  PolicyEvaluation evaluate_bid(const std::vector<float>& rank,
                                const std::vector<float>& global);

  int action_count() const { return action_count_; }

 private:
  std::vector<torch::jit::Module> actors_;
  torch::jit::Module bid_actor_;
  int action_count_;
};

using PolicySelector = std::function<PolicyBundle&(int position)>;

}  // namespace sakuradou
