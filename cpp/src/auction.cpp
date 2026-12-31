#include "auction.hpp"

#include <algorithm>
#include <stdexcept>

namespace sakuradou {
namespace {

struct BidContext {
  uint8_t mode;
  uint8_t phase;
  uint8_t highest_score;
  uint8_t provisional_rel;
  uint8_t caller_rel;
  uint8_t call_passed_rel;
  uint8_t rob_done_rel;
  uint8_t actions_taken;
  uint8_t robs;
};

int relative_index(int seat, int current) {
  if (seat < 0) return 0;
  int difference = (seat - current + 3) % 3;
  return 1 + difference; // self=1, next=2, previous=3
}

uint8_t relative_mask(uint8_t absolute_mask, int current) {
  uint8_t result = 0;
  for (int offset = 0; offset < 3; ++offset) {
    int seat = (current + offset) % 3;
    if (absolute_mask & (1u << seat)) result |= static_cast<uint8_t>(1u << offset);
  }
  return result;
}

BidContext context_from_state(const AuctionState& state) {
  BidContext context;
  context.mode = static_cast<uint8_t>(state.mode);
  context.phase = state.phase == AuctionPhase::kDone
                      ? 0
                      : static_cast<uint8_t>(state.phase);
  context.highest_score = state.highest_score;
  context.provisional_rel =
      static_cast<uint8_t>(relative_index(state.provisional, state.current));
  context.caller_rel = static_cast<uint8_t>(relative_index(state.caller, state.current));
  context.call_passed_rel = relative_mask(state.call_passed_mask, state.current);
  context.rob_done_rel = relative_mask(state.rob_done_mask, state.current);
  context.actions_taken = state.actions_taken;
  context.robs = state.robs;
  return context;
}

void encode_context(const BidContext& context, const Counts& hand,
                    std::vector<float>& rank_features,
                    std::vector<float>& global_features) {
  rank_features.assign(static_cast<size_t>(kRanks) * kBidRankFeatures, 0.0f);
  global_features.assign(kBidGlobalFeatures, 0.0f);
  for (int rank = 0; rank < kRanks; ++rank) {
    int count = std::min<int>(hand[rank], 4);
    rank_features[static_cast<size_t>(rank) * kBidRankFeatures + count] = 1.0f;
  }
  global_features[0 + std::min<int>(context.mode, 1)] = 1.0f;
  global_features[2 + std::min<int>(context.phase, 2)] = 1.0f;
  global_features[5 + std::min<int>(context.highest_score, 3)] = 1.0f;
  global_features[9 + std::min<int>(context.provisional_rel, 3)] = 1.0f;
  global_features[13 + std::min<int>(context.caller_rel, 3)] = 1.0f;
  for (int offset = 0; offset < 3; ++offset) {
    global_features[17 + offset] =
        (context.call_passed_rel & (1u << offset)) ? 1.0f : 0.0f;
    global_features[20 + offset] =
        (context.rob_done_rel & (1u << offset)) ? 1.0f : 0.0f;
  }
  global_features[23] = std::min<int>(context.actions_taken, 6) / 6.0f;
  global_features[24] = std::min<int>(context.robs, 2) / 2.0f;
  global_features[25] = std::min<int>(context.highest_score, 3) / 3.0f;
}

bool has_bit(uint8_t mask, int seat) { return (mask & (1u << seat)) != 0; }

void finish_failure(AuctionState& state) {
  state.done = true;
  state.success = false;
  state.phase = AuctionPhase::kDone;
  state.landlord_seat = 255;
  state.provisional = -1;
  state.auction_multiplier = 1;
}

void finish_success(AuctionState& state, int landlord) {
  state.done = true;
  state.success = true;
  state.phase = AuctionPhase::kDone;
  state.landlord_seat = static_cast<uint8_t>(landlord);
  state.provisional = static_cast<int8_t>(landlord);
  if (state.mode == BiddingMode::kCallRob) {
    state.auction_multiplier = static_cast<uint8_t>(1u << std::min<int>(state.robs, 6));
  } else {
    state.auction_multiplier = static_cast<uint8_t>(std::max<int>(1, state.highest_score));
  }
}

int next_robber(const AuctionState& state, int after) {
  for (int step = 1; step <= 2; ++step) {
    int seat = (after + step) % 3;
    if (state.caller == seat) continue;
    if (has_bit(state.call_passed_mask, seat)) continue;
    if (has_bit(state.rob_done_mask, seat)) continue;
    return seat;
  }
  return -1;
}

void require_legal(const AuctionState& state, uint8_t action) {
  std::vector<uint8_t> legal = legal_bid_actions(state);
  if (std::find(legal.begin(), legal.end(), action) == legal.end()) {
    throw std::invalid_argument("illegal bid action");
  }
}

}  // namespace

BiddingMode parse_bidding_mode(const std::string& name) {
  if (name == "call_rob") return BiddingMode::kCallRob;
  if (name == "bid_score") return BiddingMode::kBidScore;
  throw std::invalid_argument("unknown bidding mode: " + name);
}

const char* bidding_mode_name(BiddingMode mode) {
  return mode == BiddingMode::kCallRob ? "call_rob" : "bid_score";
}

AuctionState deal_auction(std::mt19937_64& rng, BiddingMode mode) {
  std::array<uint8_t, 54> deck{};
  int write = 0;
  for (int rank = 0; rank < 13; ++rank) {
    for (int copy = 0; copy < 4; ++copy) deck[write++] = static_cast<uint8_t>(rank);
  }
  deck[write++] = 13;
  deck[write++] = 14;
  std::shuffle(deck.begin(), deck.end(), rng);

  AuctionState state;
  state.mode = mode;
  for (int i = 0; i < 51; ++i) {
    state.hands[static_cast<size_t>(i / 17)][deck[i]]++;
  }
  for (int i = 51; i < 54; ++i) state.bottom[deck[i]]++;
  state.first_bidder = static_cast<uint8_t>(rng() % 3);
  state.current = state.first_bidder;
  state.phase = mode == BiddingMode::kCallRob ? AuctionPhase::kCall
                                              : AuctionPhase::kScore;
  state.caller = -1;
  state.provisional = -1;
  state.highest_score = 0;
  state.call_actions = 0;
  state.call_passed_mask = 0;
  state.rob_done_mask = 0;
  state.actions_taken = 0;
  state.robs = 0;
  state.done = false;
  state.success = false;
  state.landlord_seat = 255;
  state.auction_multiplier = 1;
  return state;
}

std::vector<uint8_t> legal_bid_actions(const AuctionState& state) {
  if (state.done) return {};
  std::vector<uint8_t> legal;
  if (state.phase == AuctionPhase::kCall) {
    legal = {kBidPass, kBidCall};
  } else if (state.phase == AuctionPhase::kRob) {
    legal = {kBidPass, kBidRob};
  } else if (state.phase == AuctionPhase::kScore) {
    legal.push_back(kBidPass);
    for (int score = static_cast<int>(state.highest_score) + 1; score <= 3; ++score) {
      legal.push_back(static_cast<uint8_t>(2 + score));
    }
  }
  return legal;
}

void apply_bid_action(AuctionState& state, uint8_t action) {
  require_legal(state, action);
  const int actor = state.current;
  ++state.actions_taken;

  if (state.phase == AuctionPhase::kCall) {
    ++state.call_actions;
    if (action == kBidCall) {
      state.caller = static_cast<int8_t>(actor);
      state.provisional = static_cast<int8_t>(actor);
      state.robs = 0;
      state.rob_done_mask = 0;
      int next = next_robber(state, actor);
      if (next < 0) {
        finish_success(state, actor);
      } else {
        state.phase = AuctionPhase::kRob;
        state.current = static_cast<uint8_t>(next);
      }
    } else { // PASS
      state.call_passed_mask |= static_cast<uint8_t>(1u << actor);
      if (state.call_actions >= 3) {
        finish_failure(state);
      } else {
        state.current = static_cast<uint8_t>((actor + 1) % 3);
      }
    }
    return;
  }

  if (state.phase == AuctionPhase::kRob) {
    if (action == kBidRob) {
      state.provisional = static_cast<int8_t>(actor);
      ++state.robs;
    }
    state.rob_done_mask |= static_cast<uint8_t>(1u << actor);
    int next = next_robber(state, actor);
    if (next < 0) {
      finish_success(state, state.provisional);
    } else {
      state.current = static_cast<uint8_t>(next);
    }
    return;
  }

  // Score bidding: each seat acts once; 3 points ends immediately; highest wins.
  if (action == kBidPass) {
    state.call_passed_mask |= static_cast<uint8_t>(1u << actor);
  } else {
    int score = static_cast<int>(action) - 2;
    state.highest_score = static_cast<uint8_t>(score);
    state.provisional = static_cast<int8_t>(actor);
    if (score == 3) {
      finish_success(state, actor);
      return;
    }
  }
  if (state.actions_taken >= 3) {
    if (state.provisional >= 0) {
      finish_success(state, state.provisional);
    } else {
      finish_failure(state);
    }
  } else {
    state.current = static_cast<uint8_t>((actor + 1) % 3);
  }
}

GameState finalize_auction(const AuctionState& state) {
  if (!state.done || !state.success || state.landlord_seat >= 3) {
    throw std::logic_error("cannot finalize an unsuccessful auction");
  }
  GameState game;
  int landlord = state.landlord_seat;
  for (int role = 0; role < 3; ++role) {
    int seat = (landlord + role) % 3;
    game.hands[role] = state.hands[seat];
  }
  for (int rank = 0; rank < kRanks; ++rank) {
    game.hands[0][rank] =
        static_cast<uint8_t>(game.hands[0][rank] + state.bottom[rank]);
  }
  game.bottom = state.bottom;
  game.current = 0;
  game.last_player = -1;
  game.last_action = 0;
  game.bombs = 0;
  game.landlord_plays = 0;
  game.farmer_plays = 0;
  game.over = false;
  game.winner_team = -1;
  game.auction_multiplier = state.auction_multiplier;
  return game;
}

BidRecord make_bid_record(const AuctionState& state, uint8_t action) {
  BidContext context = context_from_state(state);
  BidRecord record;
  record.hand = state.hands[state.current];
  record.mode = context.mode;
  record.phase = context.phase;
  record.highest_score = context.highest_score;
  record.provisional_rel = context.provisional_rel;
  record.caller_rel = context.caller_rel;
  record.call_passed_rel = context.call_passed_rel;
  record.rob_done_rel = context.rob_done_rel;
  record.actions_taken = context.actions_taken;
  record.robs = context.robs;
  record.action = action;
  record.seat = state.current;
  return record;
}

void encode_bid_features(const AuctionState& state,
                         std::vector<float>& rank_features,
                         std::vector<float>& global_features) {
  BidContext context = context_from_state(state);
  encode_context(context, state.hands[state.current], rank_features, global_features);
}

void encode_bid_features(const BidRecord& record,
                         std::vector<float>& rank_features,
                         std::vector<float>& global_features) {
  BidContext context{
      record.mode,
      record.phase,
      record.highest_score,
      record.provisional_rel,
      record.caller_rel,
      record.call_passed_rel,
      record.rob_done_rel,
      record.actions_taken,
      record.robs,
  };
  encode_context(context, record.hand, rank_features, global_features);
}

std::array<uint8_t, kBidRecordBytes> serialize_bid_record(const BidRecord& record) {
  std::array<uint8_t, kBidRecordBytes> out{};
  size_t pos = 0;
  for (int rank = 0; rank < kRanks; ++rank) out[pos++] = record.hand[rank];
  out[pos++] = record.mode;
  out[pos++] = record.phase;
  out[pos++] = record.highest_score;
  out[pos++] = record.provisional_rel;
  out[pos++] = record.caller_rel;
  out[pos++] = record.call_passed_rel;
  out[pos++] = record.rob_done_rel;
  out[pos++] = record.actions_taken;
  out[pos++] = record.robs;
  out[pos++] = record.action;
  out[pos++] = record.seat;
  out[pos++] = static_cast<uint8_t>(record.result);
  out[pos++] = record.multiplier;
  pos = 32; // reserved 28..31
  for (int shift = 0; shift < 64; shift += 8) {
    out[pos++] = static_cast<uint8_t>((record.game_id >> shift) & 0xff);
  }
  return out;
}

BidRecord deserialize_bid_record(const uint8_t* bytes) {
  BidRecord record;
  size_t pos = 0;
  for (int rank = 0; rank < kRanks; ++rank) record.hand[rank] = bytes[pos++];
  record.mode = bytes[pos++];
  record.phase = bytes[pos++];
  record.highest_score = bytes[pos++];
  record.provisional_rel = bytes[pos++];
  record.caller_rel = bytes[pos++];
  record.call_passed_rel = bytes[pos++];
  record.rob_done_rel = bytes[pos++];
  record.actions_taken = bytes[pos++];
  record.robs = bytes[pos++];
  record.action = bytes[pos++];
  record.seat = bytes[pos++];
  record.result = static_cast<int8_t>(bytes[pos++]);
  record.multiplier = bytes[pos++];
  pos = 32;
  record.game_id = 0;
  for (int shift = 0; shift < 64; shift += 8) {
    record.game_id |= static_cast<uint64_t>(bytes[pos++]) << shift;
  }
  return record;
}

}  // namespace sakuradou

