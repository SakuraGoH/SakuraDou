#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "model.hpp"
#include "rules.hpp"

namespace sakuradou {

struct SearchConfig {
  int depth = 2;              // extra plies searched after the root action
  int top_k = 3;              // candidate actions retained at each node
  double search_weight = 0.5; // blend of lookahead value and root Q
  double epsilon = 0.0;       // epsilon-greedy exploration for self-play
};

struct SearchChoice {
  uint16_t action = 0;
  uint8_t search_depth = 0; // extra plies actually used (0 = Q-only / random / instant win)
  float win_probability = 0.5f; // root actor's team before the action
  bool search_applied = false;
};

// Realised-state neural lookahead search. At each node the acting position's
// network supplies Q(s, .); the search keeps its top-k candidate actions,
// advances the actual trick state, and performs a team-perspective max/min
// backup. Leaf values are the acting player's best legal Q. The root blends the
// search value with the network's root Q. Epsilon-greedy picks a uniform random
// legal action (including PASS when legal) to diversify self-play.
class NeuralSearch {
 public:
  NeuralSearch(const ActionTable& table, SearchConfig config);

  SearchChoice choose(const GameState& state,
                      const std::vector<uint16_t>& legal,
                      std::mt19937_64& rng, PolicySelector& selector) const;

  const SearchConfig& config() const { return config_; }

 private:
  double value(const GameState& state, int root_team, int remaining,
               PolicySelector& selector) const;
  bool immediate_win(const GameState& state,
                     const std::vector<uint16_t>& legal,
                     uint16_t& action) const;
  void features(const GameState& state, std::vector<float>& rank,
                std::vector<float>& global) const;
  std::vector<uint16_t> top_actions(const std::vector<uint16_t>& legal,
                                    const std::vector<float>& q) const;

  const ActionTable& table_;
  SearchConfig config_;
};

}  // namespace sakuradou
