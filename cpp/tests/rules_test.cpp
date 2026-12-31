#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "rules.hpp"

using namespace sakuradou;

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::cerr << "CHECK failed at line " << __LINE__ << ": " #condition    \
                << std::endl;                                                \
      ++failures;                                                            \
    }                                                                        \
  } while (0)

Counts counts(std::initializer_list<std::pair<int, int>> entries) {
  Counts result{};
  for (const auto& [rank, count] : entries) {
    result.at(static_cast<size_t>(rank)) = static_cast<uint8_t>(count);
  }
  return result;
}

void test_table(const ActionTable& table) {
  // Locked format constant: PASS + 26,143 canonical rank-pattern actions.
  CHECK(table.size() == 26143);
  CHECK(table.info(0).type == kPass);
  CHECK(card_count(table.counts(0)) == 0);
  std::set<Counts> unique;
  for (uint16_t action = 1; action < table.size(); ++action) {
    CHECK(unique.insert(table.counts(action)).second);
    CHECK(table.info(action).type != kInvalidMove);
    CHECK(table.info(action).type >= kSingle);
    CHECK(table.info(action).type <= kFourTwoPairs);
    CHECK(card_count(table.counts(action)) <= 20);
    CHECK(table.info(action).chain_len >= 1);
    if (table.info(action).type == kSingle ||
        table.info(action).type == kPair ||
        table.info(action).type == kTriple ||
        table.info(action).type == kBomb ||
        table.info(action).type == kRocket) {
      CHECK(table.info(action).chain_len == 1);
    }
  }

  auto has = [&](const Counts& wanted, uint8_t type) {
    bool found = false;
    for (uint16_t action = 1; action < table.size(); ++action) {
      if (table.counts(action) == wanted) {
        CHECK(table.info(action).type == type);
        found = true;
      }
    }
    CHECK(found);
  };
  has(counts({{0, 1}}), kSingle);
  has(counts({{12, 2}}), kPair);
  has(counts({{13, 1}, {14, 1}}), kRocket);
  has(counts({{0, 3}, {1, 1}}), kTripleSingle);
  has(counts({{0, 3}, {1, 2}}), kTriplePair);
  has(counts({{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}}), kStraight);
  has(counts({{0, 2}, {1, 2}, {2, 2}}), kPairChain);
  has(counts({{0, 3}, {1, 3}}), kTripleChain);
  has(counts({{0, 3}, {1, 3}, {2, 2}}), kAirplaneSingles);
  has(counts({{0, 3}, {1, 3}, {2, 2}, {3, 2}}), kAirplanePairs);
  has(counts({{0, 4}, {1, 2}}), kFourTwoSingles);
  has(counts({{0, 4}, {1, 1}, {2, 1}}), kFourTwoSingles);
  has(counts({{0, 4}, {1, 2}, {2, 2}}), kFourTwoPairs);
  has(counts({{0, 4}, {1, 4}}), kFourTwoPairs);
}

void test_classifier() {
  CHECK(classify_move(counts({{0, 1}})).type == kSingle);
  CHECK(classify_move(counts({{0, 1}, {12, 1}})).type == kInvalidMove);
  CHECK(classify_move(counts({{11, 1}, {12, 1}})).type == kInvalidMove);
  CHECK(classify_move(counts({{10, 1}, {11, 1}, {12, 1}, {13, 1}, {14, 1}})).type ==
        kInvalidMove);
  CHECK(classify_move(counts({{12, 1}, {13, 1}, {14, 1}})).type == kInvalidMove);
  CHECK(classify_move(counts({{0, 2}, {1, 1}, {2, 1}})).type == kInvalidMove);
  CHECK(classify_move(counts({{0, 3}, {1, 3}, {2, 3}, {3, 2}})).type ==
        kInvalidMove);
  CHECK(classify_move(counts({{0, 3}, {1, 3}, {2, 3}, {3, 1}, {4, 1}, {5, 1}})).type ==
        kAirplaneSingles);
  CHECK(classify_move(counts({{0, 3}, {1, 3}, {2, 3}, {3, 2}})).type ==
        kInvalidMove);
  CHECK(classify_move(counts({{0, 4}, {1, 3}, {2, 1}})).type == kInvalidMove);
}

void test_beats() {
  auto single = [](int rank) { return MoveInfo{kSingle, static_cast<uint8_t>(rank), 1}; };
  auto straight = [](int rank, int length) {
    return MoveInfo{kStraight, static_cast<uint8_t>(rank),
                    static_cast<uint8_t>(length)};
  };
  CHECK(beats(single(4), single(3)));
  CHECK(!beats(single(3), single(3)));
  CHECK(beats(MoveInfo{kBomb, 0, 1}, straight(0, 5)));
  CHECK(!beats(straight(0, 5), MoveInfo{kBomb, 0, 1}));
  CHECK(beats(MoveInfo{kRocket, 0, 1}, MoveInfo{kBomb, 12, 1}));
  CHECK(!beats(MoveInfo{kBomb, 12, 1}, MoveInfo{kRocket, 0, 1}));
  CHECK(beats(MoveInfo{kBomb, 1, 1}, MoveInfo{kBomb, 0, 1}));
  CHECK(!beats(straight(1, 6), straight(0, 5)));
  CHECK(straight(1, 5).main_rank > straight(0, 5).main_rank);
  CHECK(!beats(MoveInfo{kPass, 0, 0}, single(3)));
  CHECK(!beats(MoveInfo{kFourTwoPairs, 12, 1}, MoveInfo{kBomb, 0, 1}));
}

void test_deal_and_legal(const ActionTable& table) {
  std::mt19937_64 rng(1234567);
  for (int i = 0; i < 500; ++i) {
    GameState state = deal_game(rng);
    int total = 0;
    for (int p = 0; p < 3; ++p) total += card_count(state.hands[p]);
    CHECK(total == 54);
    CHECK(card_count(state.hands[0]) == 20);
    CHECK(card_count(state.hands[1]) == 17);
    CHECK(card_count(state.hands[2]) == 17);
    CHECK(card_count(state.bottom) == 3);
    CHECK(state.current == 0);
    CHECK(state.last_player == -1);
    auto legal = legal_actions(state, table);
    CHECK(!legal.empty());
    for (uint16_t action : legal) CHECK(action != 0);
    for (int r = 0; r < 13; ++r) {
      // The bottom cards are already part of the landlord hand, and no rank can
      // exceed the four physical copies in the deck.
      CHECK(state.hands[0][r] + state.hands[1][r] + state.hands[2][r] ==
            (r < 13 ? 4 : 1));
      CHECK(state.hands[0][r] >= state.bottom[r]);
    }
  }
}

void test_random_games(const ActionTable& table) {
  std::mt19937_64 game_rng(20261230);
  for (int game = 0; game < 1200; ++game) {
    GameState state = deal_game(game_rng);
    std::mt19937_64 play_rng(static_cast<uint64_t>(game) + 99);
    int steps = 0;
    while (!state.over) {
      auto legal = legal_actions(state, table);
      CHECK(!legal.empty());
      if (state.last_player >= 0) {
        CHECK(legal.front() == 0);
        MoveInfo incumbent = last_move_info(state, table);
        for (size_t i = 1; i < legal.size(); ++i) {
          CHECK(beats(table.info(legal[i]), incumbent));
        }
      } else {
        for (uint16_t action : legal) CHECK(action != 0);
      }
      for (uint16_t action : legal) {
        const Counts& move = table.counts(action);
        for (int r = 0; r < kRanks; ++r) {
          CHECK(move[r] <= state.hands[state.current][r]);
        }
      }
      uint16_t choice = legal[play_rng() % legal.size()];
      state = apply_action(state, choice, table);
      ++steps;
      CHECK(steps <= 1000);
      if (state.over) {
        CHECK(state.winner_team == 0 || state.winner_team == 1);
      } else {
        CHECK(state.current < 3);
      }
    }
    CHECK(static_cast<int>(card_count(state.hands[0])) == 0 ||
          static_cast<int>(card_count(state.hands[1])) == 0 ||
          static_cast<int>(card_count(state.hands[2])) == 0);
  }
}

void test_final_stake_multiplier() {
  GameState state{};
  state.winner_team = 0;
  state.bombs = 0;
  state.farmer_plays = 0;
  CHECK(final_stake_multiplier(state) == 2);  // spring
  state.farmer_plays = 1;
  CHECK(final_stake_multiplier(state) == 1);
  state.bombs = 1;
  CHECK(final_stake_multiplier(state) == 2);
  state.winner_team = 1;
  state.landlord_plays = 1;
  state.bombs = 0;
  CHECK(final_stake_multiplier(state) == 2);  // anti-spring
  state.landlord_plays = 2;
  CHECK(final_stake_multiplier(state) == 1);
  state.bombs = 20;
  CHECK(final_stake_multiplier(state) == 255);
}

}  // namespace

int main() {
  try {
    ActionTable table = ActionTable::build();
    test_table(table);
    test_classifier();
    test_beats();
    test_deal_and_legal(table);
    test_random_games(table);
    test_final_stake_multiplier();

    const std::string sample_path = "/tmp/sakuradou_rules_test_action_table.bin";
    table.save(sample_path);
    ActionTable loaded = ActionTable::load(sample_path);
    CHECK(loaded.size() == table.size());
    for (size_t i = 0; i < table.size(); ++i) {
      CHECK(loaded.counts(static_cast<uint16_t>(i)) == table.counts(static_cast<uint16_t>(i)));
      CHECK(loaded.info(static_cast<uint16_t>(i)).type == table.info(static_cast<uint16_t>(i)).type);
    }
    std::remove(sample_path.c_str());
  } catch (const std::exception& error) {
    std::cerr << "C++ rules test threw: " << error.what() << std::endl;
    return 1;
  }
  if (failures != 0) {
    std::cerr << "rules_test: " << failures << " checks failed" << std::endl;
    return 1;
  }
  std::cout << "rules_test: all checks passed; action table count 26143" << std::endl;
  return 0;
}
