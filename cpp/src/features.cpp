#include "features.hpp"

#include <algorithm>
#include <stdexcept>

namespace sakuradou {
namespace {

void encode_impl(const std::array<Counts, kPlayers>& hands, const Counts& last,
                 const Counts& bottom, uint8_t current, uint8_t last_player,
                 uint8_t bombs, const MoveInfo& last_info, int action_count,
                 std::vector<float>& rank_features,
                 std::vector<float>& global_features) {
  const bool active_last = last_player != 255;
  rank_features.assign(static_cast<size_t>(kRanks) * kRankFeatures, 0.0f);
  global_features.assign(kGlobalFeatures, 0.0f);

  for (int r = 0; r < kRanks; ++r) {
    size_t offset = static_cast<size_t>(r) * kRankFeatures;
    // Only the acting player's own hand composition is observable at this node.
    int actor = std::min<int>(current, 2);
    int own_count = std::min<int>(hands[actor][r], 4);
    rank_features[offset + own_count] = 1.0f;
    offset += kHandOneHot;
    // Last move counts, one-hot 0..4.
    int last_count = active_last ? std::min<int>(last[r], 4) : 0;
    rank_features[offset + last_count] = 1.0f;
    offset += kLastOneHot;
    // Cards already played before the current table move.
    int deck_count = r < 13 ? 4 : 1;
    int played = deck_count - hands[0][r] - hands[1][r] - hands[2][r] - last_count;
    played = std::max(0, std::min(4, played));
    rank_features[offset + played] = 1.0f;
    offset += kPlayedOneHot;
    // Public bottom-card indicator, one-hot count 0..3.
    int bottom_count = std::min<int>(bottom[r], 3);
    rank_features[offset + bottom_count] = 1.0f;
  }

  global_features[std::min<int>(current, 2)] = 1.0f;
  int last_player_index = last_player == 255 ? 0 : (last_player + 1);
  global_features[3 + std::min(last_player_index, 3)] = 1.0f;
  int type = std::min<int>(last_info.type, kNumMoveTypes - 1);
  global_features[7 + type] = 1.0f;
  global_features[22] = std::min<int>(last_info.chain_len, 12) / 12.0f;
  global_features[23] = std::min<int>(last_info.main_rank, 14) / 14.0f;
  global_features[24] = std::min<int>(bombs, 8) / 8.0f;
  for (int p = 0; p < kPlayers; ++p) {
    global_features[25 + p] = std::min(20, card_count(hands[p])) / 20.0f;
  }
  (void)action_count;
}

}  // namespace

std::array<uint8_t, kRecordBytes> serialize_record(const SampleRecord& record) {
  std::array<uint8_t, kRecordBytes> out{};
  size_t pos = 0;
  for (int p = 0; p < kPlayers; ++p) {
    for (int r = 0; r < kRanks; ++r) out[pos++] = record.hands[p][r];
  }
  for (int r = 0; r < kRanks; ++r) out[pos++] = record.last[r];
  for (int r = 0; r < kRanks; ++r) out[pos++] = record.bottom[r];
  out[pos++] = record.current;
  out[pos++] = record.last_player;
  out[pos++] = record.last_type;
  out[pos++] = record.last_len;
  out[pos++] = record.last_main;
  out[pos++] = record.bombs;
  out[pos++] = 0;  // reserved
  out[pos++] = static_cast<uint8_t>(record.action & 0xff);
  out[pos++] = static_cast<uint8_t>((record.action >> 8) & 0xff);
  out[pos++] = record.position;
  out[pos++] = static_cast<uint8_t>(record.result);
  out[pos++] = record.multiplier;
  out[pos++] = 0;  // reserved
  for (int shift = 0; shift < 64; shift += 8) {
    out[pos++] = static_cast<uint8_t>((record.game_id >> shift) & 0xff);
  }
  if (pos != kRecordBytes) throw std::logic_error("internal record layout bug");
  return out;
}

SampleRecord deserialize_record(const uint8_t* bytes) {
  SampleRecord record;
  size_t pos = 0;
  for (int p = 0; p < kPlayers; ++p) {
    for (int r = 0; r < kRanks; ++r) record.hands[p][r] = bytes[pos++];
  }
  for (int r = 0; r < kRanks; ++r) record.last[r] = bytes[pos++];
  for (int r = 0; r < kRanks; ++r) record.bottom[r] = bytes[pos++];
  record.current = bytes[pos++];
  record.last_player = bytes[pos++];
  record.last_type = bytes[pos++];
  record.last_len = bytes[pos++];
  record.last_main = bytes[pos++];
  record.bombs = bytes[pos++];
  ++pos;  // reserved
  record.action = static_cast<uint16_t>(bytes[pos]) |
                  (static_cast<uint16_t>(bytes[pos + 1]) << 8);
  pos += 2;
  record.position = bytes[pos++];
  record.result = static_cast<int8_t>(bytes[pos++]);
  record.multiplier = bytes[pos++];
  ++pos;  // reserved
  record.game_id = 0;
  for (int shift = 0; shift < 64; shift += 8) {
    record.game_id |= static_cast<uint64_t>(bytes[pos++]) << shift;
  }
  if (pos != kRecordBytes) throw std::logic_error("internal record layout bug");
  return record;
}

void encode_features(const GameState& state, const Counts& last_counts,
                     const MoveInfo& last_info, std::vector<float>& rank_features,
                     std::vector<float>& global_features) {
  uint8_t last_player =
      state.last_player < 0 ? 255 : static_cast<uint8_t>(state.last_player);
  encode_impl(state.hands, last_counts, state.bottom, state.current, last_player,
              state.bombs, last_info, 0, rank_features, global_features);
}

void encode_features(const SampleRecord& record,
                     std::vector<float>& rank_features,
                     std::vector<float>& global_features) {
  Counts last{};
  MoveInfo info{kPass, 0, 0};
  if (record.last_player != 255) {
    last = record.last;
    info.type = record.last_type;
    info.chain_len = record.last_len;
    info.main_rank = record.last_main;
  }
  encode_impl(record.hands, last, record.bottom, record.current,
              record.last_player, record.bombs, info, 0, rank_features,
              global_features);
}

}  // namespace sakuradou
