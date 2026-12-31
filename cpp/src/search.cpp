#include "search.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sakuradou {

NeuralSearch::NeuralSearch(const ActionTable& table, SearchConfig config)
    : table_(table), config_(config) {
  if (config_.depth < 0) throw std::invalid_argument("search depth must be >= 0");
  if (config_.top_k < 1) throw std::invalid_argument("search top_k must be >= 1");
  if (!(config_.search_weight >= 0.0 && config_.search_weight <= 1.0)) {
    throw std::invalid_argument("search_weight must be in [0, 1]");
  }
  if (!(config_.epsilon >= 0.0 && config_.epsilon <= 1.0)) {
    throw std::invalid_argument("search epsilon must be in [0, 1]");
  }
}

void NeuralSearch::features(const GameState& state, std::vector<float>& rank,
                            std::vector<float>& global) const {
  Counts last = last_move_counts(state, table_);
  MoveInfo info = last_move_info(state, table_);
  encode_features(state, last, info, rank, global);
}

bool NeuralSearch::immediate_win(const GameState& state,
                                 const std::vector<uint16_t>& legal,
                                 uint16_t& action) const {
  int position = state.current;
  for (uint16_t candidate : legal) {
    if (candidate == 0) continue;
    const Counts& move = table_.counts(candidate);
    bool empties_hand = true;
    for (int r = 0; r < kRanks; ++r) {
      if (move[r] != state.hands[position][r]) {
        empties_hand = false;
        break;
      }
    }
    if (empties_hand) {
      action = candidate;
      return true;
    }
  }
  return false;
}

std::vector<uint16_t> NeuralSearch::top_actions(
    const std::vector<uint16_t>& legal, const std::vector<float>& q) const {
  std::vector<uint16_t> candidates = legal;
  std::sort(candidates.begin(), candidates.end(),
            [&](uint16_t a, uint16_t b) {
              if (q[a] != q[b]) return q[a] > q[b];
              return a < b;
            });
  if (static_cast<int>(candidates.size()) > config_.top_k) {
    candidates.resize(static_cast<size_t>(config_.top_k));
  }
  return candidates;
}

double NeuralSearch::value(const GameState& state, int root_team, int remaining,
                           PolicySelector& selector) const {
  if (state.over) return state.winner_team == root_team ? 1.0 : -1.0;
  const int actor = state.current;
  const bool actor_on_root_team = team_of(actor) == root_team;
  std::vector<uint16_t> legal = legal_actions(state, table_);
  uint16_t winning_action = 0;
  if (immediate_win(state, legal, winning_action)) {
    return actor_on_root_team ? 1.0 : -1.0;
  }

  PolicyBundle& model = selector(actor);
  std::vector<float> rank;
  std::vector<float> global;
  features(state, rank, global);
  std::vector<float> q = model.q_values(actor, rank, global);

  if (remaining <= 0) {
    // Leaf evaluation: the acting player's best legal Q, converted to the
    // root player's team perspective.
    float best_q = -std::numeric_limits<float>::infinity();
    for (uint16_t action : legal) best_q = std::max(best_q, q[action]);
    return actor_on_root_team ? static_cast<double>(best_q)
                              : -static_cast<double>(best_q);
  }

  std::vector<uint16_t> candidates = top_actions(legal, q);
  double best = actor_on_root_team ? -std::numeric_limits<double>::infinity()
                                   : std::numeric_limits<double>::infinity();
  for (uint16_t action : candidates) {
    GameState child = apply_action(state, action, table_);
    double child_value;
    if (child.over) {
      child_value = child.winner_team == root_team ? 1.0 : -1.0;
    } else {
      child_value = value(child, root_team, remaining - 1, selector);
    }
    if (actor_on_root_team) {
      best = std::max(best, child_value);
    } else {
      best = std::min(best, child_value);
    }
  }
  return best;
}

SearchChoice NeuralSearch::choose(const GameState& state,
                                  const std::vector<uint16_t>& legal,
                                  std::mt19937_64& rng,
                                  PolicySelector& selector) const {
  if (legal.empty()) throw std::runtime_error("search received no legal actions");
  if (state.over) throw std::runtime_error("search called on a finished game");

  const int actor = state.current;
  uint16_t winning_action = 0;
  if (immediate_win(state, legal, winning_action)) {
    return SearchChoice{winning_action, 0, 1.0f, false};
  }

  PolicyBundle& model = selector(actor);
  std::vector<float> rank;
  std::vector<float> global;
  features(state, rank, global);
  PolicyEvaluation evaluation = model.evaluate_play(actor, rank, global);
  std::vector<float> q = std::move(evaluation.q);
  float win_probability = evaluation.win_probability;

  // Exploration is uniform over every legal action, including PASS when legal.
  // The root is evaluated first so the replay can still record a win probability.
  if (config_.epsilon > 0.0) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    if (unit(rng) < config_.epsilon) {
      std::uniform_int_distribution<size_t> pick(0, legal.size() - 1);
      return SearchChoice{legal[pick(rng)], 0, win_probability, false};
    }
  }

  std::vector<uint16_t> candidates = top_actions(legal, q);
  const int root_team = team_of(actor);
  uint16_t best_action = candidates.front();
  double best_score = -std::numeric_limits<double>::infinity();
  double best_q = -std::numeric_limits<double>::infinity();
  for (uint16_t action : candidates) {
    double score = static_cast<double>(q[action]);
    if (config_.depth > 0) {
      GameState child = apply_action(state, action, table_);
      double lookahead;
      if (child.over) {
        lookahead = child.winner_team == root_team ? 1.0 : -1.0;
      } else {
        lookahead = value(child, root_team, config_.depth - 1, selector);
      }
      score = config_.search_weight * lookahead +
              (1.0 - config_.search_weight) * static_cast<double>(q[action]);
    }
    if (score > best_score + 1e-12 ||
        (std::abs(score - best_score) <= 1e-12 && q[action] > best_q)) {
      best_score = score;
      best_q = q[action];
      best_action = action;
    }
  }
  return SearchChoice{best_action, static_cast<uint8_t>(config_.depth),
                      win_probability, config_.depth > 0};
}

}  // namespace sakuradou
