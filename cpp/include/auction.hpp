#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "rules.hpp"

namespace sakuradou {

constexpr int kBidActionCount = 6;
constexpr int kBidRankFeatures = 5;
constexpr int kBidGlobalFeatures = 32;
constexpr int kBidRecordBytes = 64;

enum BidAction : uint8_t {
  kBidPass = 0,
  kBidCall = 1,
  kBidRob = 2,
  kBidOne = 3,
  kBidTwo = 4,
  kBidThree = 5,
};

enum class BiddingMode : uint8_t {
  kCallRob = 0, // Happy Dou Dizhu style: call landlord, then one rob chance each
  kBidScore = 1, // JJ style: 1/2/3 points, 3 ends immediately, highest wins
};

enum class AuctionPhase : uint8_t {
  kCall = 0,
  kRob = 1,
  kScore = 2,
  kDone = 3,
};

BiddingMode parse_bidding_mode(const std::string& name);
const char* bidding_mode_name(BiddingMode mode);

struct BidRecord {
  Counts hand{}; // the acting seat's 17 cards only
  uint8_t mode = 0;
  uint8_t phase = 0;
  uint8_t highest_score = 0;
  uint8_t provisional_rel = 0; // 0 none, 1 self, 2 next, 3 previous
  uint8_t caller_rel = 0;      // 0 none, 1 self, 2 next, 3 previous
  uint8_t call_passed_rel = 0; // absolute-seat pass mask relative to actor
  uint8_t rob_done_rel = 0;    // absolute-seat rob-done mask relative to actor
  uint8_t actions_taken = 0;
  uint8_t robs = 0;
  uint8_t action = 0;
  uint8_t seat = 0;
  int8_t result = 0; // relative to this seat's final team
  uint8_t multiplier = 1;
  uint64_t game_id = 0;
};

// Seat-oriented pre-landlord state. Seats are 0,1,2 in fixed counter-clockwise
// order; only after the auction do we relabel seats to roles landlord/down/up.
struct AuctionState {
  std::array<Counts, kPlayers> hands{};
  Counts bottom{};
  BiddingMode mode = BiddingMode::kCallRob;
  AuctionPhase phase = AuctionPhase::kCall;
  uint8_t first_bidder = 0;
  uint8_t current = 0;
  int8_t caller = -1;
  int8_t provisional = -1; // caller, latest robber, or current highest bidder
  uint8_t highest_score = 0;
  uint8_t call_actions = 0;
  uint8_t call_passed_mask = 0; // absolute seat bits
  uint8_t rob_done_mask = 0;    // absolute seat bits
  uint8_t actions_taken = 0;
  uint8_t robs = 0;
  bool done = false;
  bool success = false;
  uint8_t landlord_seat = 255;
  uint8_t auction_multiplier = 1; // call/rob: 2^robs; score: highest score
};

AuctionState deal_auction(std::mt19937_64& rng, BiddingMode mode);
std::vector<uint8_t> legal_bid_actions(const AuctionState& state);
void apply_bid_action(AuctionState& state, uint8_t action);

// Converts a successful auction into the role-normalised card-play state:
// role 0 = landlord (winner + bottom cards), role 1 = landlord_down,
// role 2 = landlord_up. Seats are relabelled by (seat - landlord + 3) % 3.
GameState finalize_auction(const AuctionState& state);
inline int seat_to_role(int landlord_seat, int seat) {
  return (seat - landlord_seat + 3) % 3;
}

BidRecord make_bid_record(const AuctionState& state, uint8_t action);
std::array<uint8_t, kBidRecordBytes> serialize_bid_record(const BidRecord& record);
BidRecord deserialize_bid_record(const uint8_t* bytes);

// Bid features. The 15 rank tokens encode only the acting seat's own hand.
// Global context is 32-dim and relative to the acting seat.
void encode_bid_features(const AuctionState& state, std::vector<float>& rank_features,
                         std::vector<float>& global_features);
void encode_bid_features(const BidRecord& record, std::vector<float>& rank_features,
                         std::vector<float>& global_features);

}  // namespace sakuradou

