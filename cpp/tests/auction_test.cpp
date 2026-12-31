#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "auction.hpp"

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

AuctionState initial(BiddingMode mode, int first_bidder = 0) {
  AuctionState state;
  state.mode = mode;
  state.phase = mode == BiddingMode::kCallRob ? AuctionPhase::kCall
                                              : AuctionPhase::kScore;
  state.first_bidder = static_cast<uint8_t>(first_bidder);
  state.current = static_cast<uint8_t>(first_bidder);
  state.hands[0][0] = 1;
  state.hands[1][1] = 1;
  state.hands[2][2] = 1;
  state.bottom[3] = 1;
  return state;
}

bool contains(const std::vector<uint8_t>& legal, uint8_t action) {
  return std::find(legal.begin(), legal.end(), action) != legal.end();
}

void expect_illegal(AuctionState state, uint8_t action) {
  bool threw = false;
  try {
    apply_bid_action(state, action);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

void test_call_rob_flows() {
  // A calls, B passes, C passes -> A landlord, no multiplier increase.
  {
    AuctionState state = initial(BiddingMode::kCallRob);
    CHECK((legal_bid_actions(state) == std::vector<uint8_t>{kBidPass, kBidCall}));
    expect_illegal(state, kBidRob);
    apply_bid_action(state, kBidCall);
    CHECK(state.phase == AuctionPhase::kRob && state.current == 1);
    apply_bid_action(state, kBidPass);
    CHECK(state.current == 2);
    apply_bid_action(state, kBidPass);
    CHECK(state.done && state.success);
    CHECK(state.landlord_seat == 0);
    CHECK(state.auction_multiplier == 1);
    CHECK(state.caller == 0);
    CHECK(state.robs == 0);
  }

  // A calls, B passes, C robs -> C landlord, x2. A cannot rob back.
  {
    AuctionState state = initial(BiddingMode::kCallRob);
    apply_bid_action(state, kBidCall);
    apply_bid_action(state, kBidPass);
    apply_bid_action(state, kBidRob);
    CHECK(state.done && state.success);
    CHECK(state.landlord_seat == 2);
    CHECK(state.caller == 0);
    CHECK(state.robs == 1);
    CHECK(state.auction_multiplier == 2);
  }

  // A calls, B robs, C passes -> B landlord; original caller gets no counter-rob.
  {
    AuctionState state = initial(BiddingMode::kCallRob);
    apply_bid_action(state, kBidCall);
    apply_bid_action(state, kBidRob);
    CHECK(state.current == 2);
    apply_bid_action(state, kBidPass);
    CHECK(state.done && state.success);
    CHECK(state.landlord_seat == 1);
    CHECK(state.robs == 1);
    CHECK(state.auction_multiplier == 2);
  }

  // A calls, B robs, C robs -> last robber C, x4.
  {
    AuctionState state = initial(BiddingMode::kCallRob);
    apply_bid_action(state, kBidCall);
    apply_bid_action(state, kBidRob);
    apply_bid_action(state, kBidRob);
    CHECK(state.done && state.success);
    CHECK(state.landlord_seat == 2);
    CHECK(state.robs == 2);
    CHECK(state.auction_multiplier == 4);
  }

  // A passes, B calls, C robs -> C landlord, x2.
  {
    AuctionState state = initial(BiddingMode::kCallRob);
    apply_bid_action(state, kBidPass);
    CHECK(state.current == 1 && state.call_passed_mask == 0b001);
    apply_bid_action(state, kBidCall);
    CHECK(state.phase == AuctionPhase::kRob && state.current == 2);
    CHECK(state.caller == 1);
    apply_bid_action(state, kBidRob);
    CHECK(state.done && state.success);
    CHECK(state.landlord_seat == 2);
    CHECK(state.auction_multiplier == 2);
  }

  // A calls, B passes, C passes: B is not skipped forever, but cannot rob after pass.
  {
    AuctionState state = initial(BiddingMode::kCallRob);
    apply_bid_action(state, kBidCall);
    apply_bid_action(state, kBidPass);
    CHECK(state.phase == AuctionPhase::kRob && state.current == 2);
    // Seat 0 is the caller and gets no second rob chance.
    CHECK(contains(legal_bid_actions(state), kBidRob));
    apply_bid_action(state, kBidPass);
    CHECK(state.done && state.landlord_seat == 0);
  }

  // First two pass, third calls -> automatic landlord, no rob phase.
  {
    AuctionState state = initial(BiddingMode::kCallRob);
    apply_bid_action(state, kBidPass);
    apply_bid_action(state, kBidPass);
    apply_bid_action(state, kBidCall);
    CHECK(state.done && state.success);
    CHECK(state.landlord_seat == 2);
    CHECK(state.phase == AuctionPhase::kDone);
    CHECK(state.auction_multiplier == 1);
    CHECK(state.robs == 0);
  }

  // All pass -> failed auction / re-deal.
  {
    AuctionState state = initial(BiddingMode::kCallRob);
    apply_bid_action(state, kBidPass);
    apply_bid_action(state, kBidPass);
    apply_bid_action(state, kBidPass);
    CHECK(state.done && !state.success);
    CHECK(state.landlord_seat == 255);
  }
}

void test_score_flows() {
  // A bids 1, B bids 2, C passes -> B wins with 2 points.
  {
    AuctionState state = initial(BiddingMode::kBidScore);
    CHECK((legal_bid_actions(state) ==
           std::vector<uint8_t>{kBidPass, kBidOne, kBidTwo, kBidThree}));
    expect_illegal(state, kBidCall);
    apply_bid_action(state, kBidOne);
    CHECK(state.current == 1 && state.highest_score == 1);
    CHECK((legal_bid_actions(state) ==
           std::vector<uint8_t>{kBidPass, kBidTwo, kBidThree}));
    expect_illegal(state, kBidOne);
    apply_bid_action(state, kBidTwo);
    CHECK(state.current == 2 && state.highest_score == 2);
    CHECK((legal_bid_actions(state) == std::vector<uint8_t>{kBidPass, kBidThree}));
    apply_bid_action(state, kBidPass);
    CHECK(state.done && state.success);
    CHECK(state.landlord_seat == 1);
    CHECK(state.highest_score == 2);
    CHECK(state.auction_multiplier == 2);
  }

  // A bids 1, B bids 3 -> immediate win, no third action.
  {
    AuctionState state = initial(BiddingMode::kBidScore);
    apply_bid_action(state, kBidOne);
    apply_bid_action(state, kBidThree);
    CHECK(state.done && state.success);
    CHECK(state.landlord_seat == 1);
    CHECK(state.actions_taken == 2);
    CHECK(state.highest_score == 3);
    CHECK(state.auction_multiplier == 3);
  }

  // All pass -> failure / re-deal.
  {
    AuctionState state = initial(BiddingMode::kBidScore);
    apply_bid_action(state, kBidPass);
    apply_bid_action(state, kBidPass);
    apply_bid_action(state, kBidPass);
    CHECK(state.done && !state.success);
    CHECK(state.landlord_seat == 255);
  }

  // A passes, B bids 1, C bids 2 -> highest C after three actions.
  {
    AuctionState state = initial(BiddingMode::kBidScore);
    apply_bid_action(state, kBidPass);
    apply_bid_action(state, kBidOne);
    apply_bid_action(state, kBidTwo);
    CHECK(state.done && state.success);
    CHECK(state.landlord_seat == 2);
    CHECK(state.highest_score == 2);
    CHECK(state.auction_multiplier == 2);
  }
}

void test_finalize_and_records() {
  std::mt19937_64 rng(20261230);
  for (int trial = 0; trial < 200; ++trial) {
    AuctionState state = deal_auction(rng, BiddingMode::kCallRob);
    AuctionState original = state;
    int total = card_count(state.bottom);
    for (int seat = 0; seat < 3; ++seat) {
      CHECK(card_count(state.hands[seat]) == 17);
      total += card_count(state.hands[seat]);
      CHECK(state.first_bidder < 3);
      CHECK(state.current == state.first_bidder);
    }
    CHECK(total == 54);
    // Force seat 0 to call, then others pass.
    state.current = 0;
    apply_bid_action(state, kBidCall);
    apply_bid_action(state, kBidPass);
    apply_bid_action(state, kBidPass);
    CHECK(state.success && state.landlord_seat == 0);
    GameState game = finalize_auction(state);
    CHECK(game.current == 0);
    CHECK(game.auction_multiplier == 1);
    for (int rank = 0; rank < kRanks; ++rank) {
      CHECK(game.hands[0][rank] ==
            original.hands[0][rank] + original.bottom[rank]);
      CHECK(game.hands[1][rank] == original.hands[1][rank]);
      CHECK(game.hands[2][rank] == original.hands[2][rank]);
    }
  }

  // Record/state feature parity on several active auction states.
  AuctionState state = initial(BiddingMode::kCallRob);
  apply_bid_action(state, kBidPass); // seat 0 passed, current seat 1
  apply_bid_action(state, kBidCall); // seat 1 calls, current seat 2 (rob phase)
  BidRecord record = make_bid_record(state, kBidRob);
  CHECK(record.seat == 2);
  CHECK(record.caller_rel == 3); // caller seat 1 is previous relative to current seat 2
  CHECK((record.call_passed_rel & 0b010) != 0); // seat 0 is the next seat
  std::vector<float> rank_state, global_state, rank_record, global_record;
  encode_bid_features(state, rank_state, global_state);
  encode_bid_features(record, rank_record, global_record);
  CHECK(rank_state.size() == static_cast<size_t>(kRanks * kBidRankFeatures));
  CHECK(global_state.size() == static_cast<size_t>(kBidGlobalFeatures));
  CHECK(rank_state == rank_record);
  CHECK(global_state == global_record);
  CHECK(global_state[2 + 1] == 1.0f); // rob phase
  CHECK(global_state[13 + 3] == 1.0f); // caller is previous seat
  CHECK(global_state[17 + 1] == 1.0f); // next seat passed
  CHECK(global_state[9 + 3] == 1.0f); // provisional (caller) is previous seat

  auto bytes = serialize_bid_record(record);
  BidRecord decoded = deserialize_bid_record(bytes.data());
  CHECK(decoded.hand == record.hand);
  CHECK(decoded.caller_rel == record.caller_rel);
  CHECK(decoded.action == record.action);
  CHECK(decoded.seat == record.seat);
  CHECK(decoded.game_id == record.game_id);

  // Score mode features: after A bids 1, current B sees highest_score=1,
  // provisional (highest bidder) = previous, phase = score.
  AuctionState score = initial(BiddingMode::kBidScore);
  apply_bid_action(score, kBidOne);
  BidRecord score_record = make_bid_record(score, kBidTwo);
  encode_bid_features(score, rank_state, global_state);
  encode_bid_features(score_record, rank_record, global_record);
  CHECK(rank_state == rank_record);
  CHECK(global_state == global_record);
  CHECK(global_state[0 + 1] == 1.0f);
  CHECK(global_state[2 + 2] == 1.0f);
  CHECK(global_state[5 + 1] == 1.0f);
  CHECK(global_state[9 + 3] == 1.0f);
}

void test_random_auction_termination() {
  std::mt19937_64 rng(998877);
  for (int mode_index = 0; mode_index < 2; ++mode_index) {
    BiddingMode mode = mode_index == 0 ? BiddingMode::kCallRob : BiddingMode::kBidScore;
    for (int game = 0; game < 2000; ++game) {
      AuctionState state = deal_auction(rng, mode);
      std::mt19937_64 choice_rng(static_cast<uint64_t>(game) + 77 + mode_index * 10000);
      int steps = 0;
      while (!state.done) {
        std::vector<uint8_t> legal = legal_bid_actions(state);
        CHECK(!legal.empty());
        uint8_t action = legal[choice_rng() % legal.size()];
        BidRecord before = make_bid_record(state, action);
        std::vector<float> rank_state, global_state, rank_record, global_record;
        encode_bid_features(state, rank_state, global_state);
        encode_bid_features(before, rank_record, global_record);
        CHECK(rank_state == rank_record);
        CHECK(global_state == global_record);
        apply_bid_action(state, action);
        ++steps;
        CHECK(steps <= 3);
        if (state.done) {
          CHECK(state.landlord_seat < 3 || (!state.success && state.landlord_seat == 255));
        }
      }
      if (state.success) {
        CHECK(state.landlord_seat < 3);
        CHECK(state.auction_multiplier >= 1);
        GameState game_state = finalize_auction(state);
        int total = 0;
        for (int role = 0; role < 3; ++role) total += card_count(game_state.hands[role]);
        CHECK(total == 54);
        CHECK(card_count(game_state.hands[0]) == 20);
        CHECK(card_count(game_state.hands[1]) == 17);
        CHECK(card_count(game_state.hands[2]) == 17);
      } else {
        CHECK(state.landlord_seat == 255);
      }
    }
  }
}

void test_stake_multiplier_includes_auction() {
  GameState state{};
  state.winner_team = 0;
  state.bombs = 1;
  state.farmer_plays = 1;
  state.auction_multiplier = 4;
  CHECK(final_stake_multiplier(state) == 8);
  GameState no_bid = state;
  no_bid.auction_multiplier = 1;
  CHECK(final_stake_multiplier(no_bid) == 2);
  CHECK(seat_to_role(1, 0) == 2);
  CHECK(seat_to_role(1, 1) == 0);
  CHECK(seat_to_role(1, 2) == 1);
}

}  // namespace

int main() {
  try {
    test_call_rob_flows();
    test_score_flows();
    test_finalize_and_records();
    test_random_auction_termination();
    test_stake_multiplier_includes_auction();
  } catch (const std::exception& error) {
    std::cerr << "auction_test threw: " << error.what() << std::endl;
    return 1;
  }
  if (failures != 0) {
    std::cerr << "auction_test: " << failures << " checks failed" << std::endl;
    return 1;
  }
  std::cout << "auction_test: call/rob, score bidding, records and features passed"
            << std::endl;
  return 0;
}
