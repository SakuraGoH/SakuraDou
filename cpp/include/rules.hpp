#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace sakuradou {

constexpr int kRanks = 15;          // 3..2, small joker, big joker
constexpr int kPlayers = 3;
constexpr int kRecordBytes = 96;

enum MoveType : uint8_t {
  kPass = 0,
  kSingle = 1,
  kPair = 2,
  kTriple = 3,
  kBomb = 4,
  kRocket = 5,
  kTripleSingle = 6,
  kTriplePair = 7,
  kStraight = 8,
  kPairChain = 9,
  kTripleChain = 10,
  kAirplaneSingles = 11,
  kAirplanePairs = 12,
  kFourTwoSingles = 13,
  kFourTwoPairs = 14,
  kNumMoveTypes = 15,
  kInvalidMove = 255
};

struct MoveInfo {
  uint8_t type = kPass;
  uint8_t main_rank = 0;
  uint8_t chain_len = 0;
};

using Counts = std::array<uint8_t, kRanks>;

int card_count(const Counts& counts);

// Classifies a canonical rank-count vector. Suits are deliberately ignored:
// choosing which physical suit to play among equal ranks has no strategic or
// state effect in Dou Dizhu, so the action table uses rank patterns only.
MoveInfo classify_move(const Counts& counts);

class ActionTable {
 public:
  static ActionTable build();
  static ActionTable load(const std::string& path);
  void save(const std::string& path) const;

  const Counts& counts(uint16_t action) const { return counts_.at(action); }
  const MoveInfo& info(uint16_t action) const { return info_.at(action); }
  size_t size() const { return counts_.size(); }

 private:
  std::vector<Counts> counts_;
  std::vector<MoveInfo> info_;
};

// Player positions are role-normalised and fixed:
//   0 = landlord
//   1 = landlord_down (the next player after the landlord)
//   2 = landlord_up   (the player before the landlord)
// Turn order is 0 -> 1 -> 2 -> 0. Team 0 is the landlord, team 1 is farmers.
inline int team_of(int position) { return position == 0 ? 0 : 1; }
inline int next_player(int position) { return (position + 1) % kPlayers; }

struct GameState {
  std::array<Counts, kPlayers> hands{};
  Counts bottom{};
  uint8_t current = 0;
  int8_t last_player = -1;  // -1 means the current player leads a new trick
  uint16_t last_action = 0; // valid only while last_player >= 0
  uint8_t bombs = 0;        // bombs and rockets played so far
  uint8_t landlord_plays = 0; // non-pass actions taken by the landlord
  uint8_t farmer_plays = 0;   // non-pass actions taken by either farmer
  uint8_t auction_multiplier = 1; // call/rob 2^robs, or winning bid score
  bool over = false;
  int8_t winner_team = -1;  // 0 = landlord, 1 = farmers
};

Counts last_move_counts(const GameState& state, const ActionTable& table);
MoveInfo last_move_info(const GameState& state, const ActionTable& table);

std::vector<uint16_t> legal_actions(const GameState& state,
                                    const ActionTable& table);

// True when follower beats incumbent. PASS is never a legal follower of a real
// move and is handled separately by legal_actions().
bool beats(const MoveInfo& follower, const MoveInfo& incumbent);

// Applies a legal action. The caller must pass an id returned by legal_actions.
GameState apply_action(const GameState& state, uint16_t action,
                       const ActionTable& table);

// Deals 17 cards to each seat, picks a random landlord, gives that landlord the
// three bottom cards, and relabels the seats to the fixed role order above.
// This is the DouZero training convention: no bidding phase in self-play.
GameState deal_game(std::mt19937_64& rng);

// Classic stake multiplier: 2^bombs * 2 for spring/anti-spring, clamped to 255.
// This is recorded for diagnostics; RL rewards stay at +1/-1 because the team
// win/loss objective is unchanged by stakes.
uint8_t final_stake_multiplier(const GameState& state);

}  // namespace sakuradou
