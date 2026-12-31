#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "rules.hpp"

namespace sakuradou {

// Rank tokens contain only information available to the acting player:
// own-hand count one-hot, last-move count one-hot, publicly played count
// one-hot, and the public bottom-card count one-hot. Opponents' hand
// compositions are deliberately never encoded; only their remaining card
// totals appear in the global token.
constexpr int kRankFeatures = 19;
constexpr int kGlobalFeatures = 28;
constexpr int kHandOneHot = 5;
constexpr int kLastOneHot = 5;
constexpr int kPlayedOneHot = 5;
constexpr int kBottomOneHot = 4;

// The exact bytes written to *.sds shards. One record is one decision point.
// Byte layout (little-endian, no struct padding):
//   0..44   hands[3][15]       (role 0, role 1, role 2)
//   45..59  last_move[15]
//   60..74  bottom[15]
//   75      current
//   76      last_player (255 = none)
//   77      last_move type
//   78      last_move chain_len
//   79      last_move main_rank
//   80      bombs before the action
//   81      reserved (0)
//   82..83  action id (uint16)
//   84      position (equals current at the decision point)
//   85      result relative to position's team, signed int8 (-1 or +1)
//   86      final stake multiplier clamped to 255
//   87      reserved (0)
//   88..95  game id (uint64)
struct SampleRecord {
  std::array<Counts, kPlayers> hands{};
  Counts last{};
  Counts bottom{};
  uint8_t current = 0;
  uint8_t last_player = 255;
  uint8_t last_type = kPass;
  uint8_t last_len = 0;
  uint8_t last_main = 0;
  uint8_t bombs = 0;
  uint16_t action = 0;
  uint8_t position = 0;
  int8_t result = 0;
  uint8_t multiplier = 1;
  uint64_t game_id = 0;
};

std::array<uint8_t, kRecordBytes> serialize_record(const SampleRecord& record);
SampleRecord deserialize_record(const uint8_t* bytes);

// Feature encoding shared in layout with sakuradou/features.py. The C++ version
// is used directly by search and self-play; Python re-implements the same
// deterministic mapping for training.
void encode_features(const GameState& state, const Counts& last_counts,
                     const MoveInfo& last_info, std::vector<float>& rank_features,
                     std::vector<float>& global_features);

void encode_features(const SampleRecord& record,
                     std::vector<float>& rank_features,
                     std::vector<float>& global_features);

}  // namespace sakuradou
