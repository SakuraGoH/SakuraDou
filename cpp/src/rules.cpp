#include "rules.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>

namespace sakuradou {
namespace {

constexpr char kMagic[8] = {'S', 'D', 'S', 'A', '1', '\0', '\0', '\0'};
constexpr uint32_t kFormatVersion = 1;

bool is_sequence_rank(int rank) { return rank >= 0 && rank <= 11; }

bool consecutive_sequence(const std::vector<int>& ranks) {
  if (ranks.empty()) return false;
  for (size_t i = 0; i < ranks.size(); ++i) {
    if (!is_sequence_rank(ranks[i])) return false;
    if (i > 0 && ranks[i] != ranks[i - 1] + 1) return false;
  }
  return true;
}

MoveInfo invalid_move() { return MoveInfo{kInvalidMove, 0, 0}; }

uint32_t read_u32(std::istream& in) {
  uint8_t bytes[4];
  in.read(reinterpret_cast<char*>(bytes), 4);
  if (!in) throw std::runtime_error("action table is truncated");
  return static_cast<uint32_t>(bytes[0]) |
         (static_cast<uint32_t>(bytes[1]) << 8) |
         (static_cast<uint32_t>(bytes[2]) << 16) |
         (static_cast<uint32_t>(bytes[3]) << 24);
}

void write_u32(std::ostream& out, uint32_t value) {
  uint8_t bytes[4] = {
      static_cast<uint8_t>(value & 0xff),
      static_cast<uint8_t>((value >> 8) & 0xff),
      static_cast<uint8_t>((value >> 16) & 0xff),
      static_cast<uint8_t>((value >> 24) & 0xff),
  };
  out.write(reinterpret_cast<const char*>(bytes), 4);
}

}  // namespace

int card_count(const Counts& counts) {
  int total = 0;
  for (uint8_t value : counts) total += value;
  return total;
}

MoveInfo classify_move(const Counts& counts) {
  int n = card_count(counts);
  if (n == 0) return MoveInfo{kPass, 0, 0};

  std::vector<std::pair<int, int>> nonzero;
  std::array<int, 5> histogram{};
  std::vector<int> quad_ranks;
  for (int r = 0; r < kRanks; ++r) {
    int c = counts[r];
    if (c > 4) return invalid_move();
    if (c > 0) {
      nonzero.emplace_back(r, c);
      histogram[c]++;
    }
    if (c == 4) quad_ranks.push_back(r);
  }

  if (n == 1) return MoveInfo{kSingle, static_cast<uint8_t>(nonzero[0].first), 1};
  if (n == 2) {
    if (counts[13] == 1 && counts[14] == 1) return MoveInfo{kRocket, 0, 1};
    if (nonzero.size() == 1 && nonzero[0].second == 2) {
      return MoveInfo{kPair, static_cast<uint8_t>(nonzero[0].first), 1};
    }
    return invalid_move();
  }
  if (n == 3) {
    if (nonzero.size() == 1 && nonzero[0].second == 3) {
      return MoveInfo{kTriple, static_cast<uint8_t>(nonzero[0].first), 1};
    }
    return invalid_move();
  }
  if (n == 4) {
    if (nonzero.size() == 1 && nonzero[0].second == 4) {
      return MoveInfo{kBomb, static_cast<uint8_t>(nonzero[0].first), 1};
    }
    if (nonzero.size() == 2 &&
        ((nonzero[0].second == 3 && nonzero[1].second == 1) ||
         (nonzero[0].second == 1 && nonzero[1].second == 3))) {
      int main_rank = nonzero[0].second == 3 ? nonzero[0].first : nonzero[1].first;
      return MoveInfo{kTripleSingle, static_cast<uint8_t>(main_rank), 1};
    }
    return invalid_move();
  }
  if (n == 5) {
    if (nonzero.size() == 2 &&
        ((nonzero[0].second == 3 && nonzero[1].second == 2) ||
         (nonzero[0].second == 2 && nonzero[1].second == 3))) {
      int main_rank = nonzero[0].second == 3 ? nonzero[0].first : nonzero[1].first;
      return MoveInfo{kTriplePair, static_cast<uint8_t>(main_rank), 1};
    }
  }

  // Straights: at least five distinct consecutive single ranks, never 2/jokers.
  if (n >= 5 && histogram[1] == static_cast<int>(nonzero.size())) {
    std::vector<int> ranks;
    for (const auto& [rank, count] : nonzero) ranks.push_back(rank);
    if (nonzero.size() >= 5 && consecutive_sequence(ranks)) {
      return MoveInfo{kStraight, static_cast<uint8_t>(ranks.front()),
                      static_cast<uint8_t>(ranks.size())};
    }
  }

  // Serial pairs and serial triples (without wings).
  if (n >= 6 && n % 2 == 0 && histogram[2] == static_cast<int>(nonzero.size()) &&
      nonzero.size() >= 3) {
    std::vector<int> ranks;
    for (const auto& [rank, count] : nonzero) ranks.push_back(rank);
    if (consecutive_sequence(ranks)) {
      return MoveInfo{kPairChain, static_cast<uint8_t>(ranks.front()),
                      static_cast<uint8_t>(ranks.size())};
    }
  }
  if (n >= 6 && n % 3 == 0 && histogram[3] == static_cast<int>(nonzero.size()) &&
      nonzero.size() >= 2) {
    std::vector<int> ranks;
    for (const auto& [rank, count] : nonzero) ranks.push_back(rank);
    if (consecutive_sequence(ranks)) {
      return MoveInfo{kTripleChain, static_cast<uint8_t>(ranks.front()),
                      static_cast<uint8_t>(ranks.size())};
    }
  }

  // Four with two single kickers: 4+1+1 or 4+2 (a pair used as two singles).
  if (n == 6 && quad_ranks.size() == 1 && histogram[4] == 1 &&
      (histogram[3] == 0) &&
      ((histogram[1] == 2 && histogram[2] == 0) ||
       (histogram[1] == 0 && histogram[2] == 1))) {
    return MoveInfo{kFourTwoSingles, static_cast<uint8_t>(quad_ranks[0]), 1};
  }

  // Four with two pairs: 4+2+2, or 4+4 (the second bomb is used as two pairs).
  if (n == 8) {
    if (quad_ranks.size() == 2 && histogram[4] == 2) {
      return MoveInfo{kFourTwoPairs,
                      static_cast<uint8_t>(std::max(quad_ranks[0], quad_ranks[1])),
                      1};
    }
    if (quad_ranks.size() == 1 && histogram[4] == 1 && histogram[2] == 2) {
      return MoveInfo{kFourTwoPairs, static_cast<uint8_t>(quad_ranks[0]), 1};
    }
  }

  // Airplanes. Every triple rank must form one consecutive run; wings must not
  // contain another triple or a four-of-a-kind.
  if (histogram[4] == 0) {
    std::vector<int> triple_ranks;
    for (const auto& [rank, count] : nonzero) {
      if (count == 3) triple_ranks.push_back(rank);
    }
    if (triple_ranks.size() >= 2 && consecutive_sequence(triple_ranks)) {
      int length = static_cast<int>(triple_ranks.size());
      int outside_kinds = 0;
      int outside_cards = 0;
      bool all_outside_singles_or_pairs = true;
      bool all_outside_pairs = true;
      for (const auto& [rank, count] : nonzero) {
        if (count == 3) continue;
        ++outside_kinds;
        outside_cards += count;
        if (count > 2) all_outside_singles_or_pairs = false;
        if (count != 2) all_outside_pairs = false;
      }
      if ((n == 4 * length || n == 5 * length) && outside_cards == length * 1 &&
          all_outside_singles_or_pairs) {
        return MoveInfo{kAirplaneSingles, static_cast<uint8_t>(triple_ranks.front()),
                        static_cast<uint8_t>(length)};
      }
      if (n == 5 * length && outside_kinds == length && all_outside_pairs &&
          outside_cards == 2 * length) {
        return MoveInfo{kAirplanePairs, static_cast<uint8_t>(triple_ranks.front()),
                        static_cast<uint8_t>(length)};
      }
    }
  }

  return invalid_move();
}

ActionTable ActionTable::build() {
  // Map pattern -> expected type. Emplacing duplicates verifies that generation
  // never produces the same rank vector under two interpretations.
  std::map<Counts, uint8_t> unique;
  auto add = [&](const Counts& counts, uint8_t expected_type) {
    int total = card_count(counts);
    if (total <= 0 || total > 20) {
      throw std::logic_error("generated an invalid card count");
    }
    for (int r = 0; r < kRanks; ++r) {
      int limit = r < 13 ? 4 : 1;
      if (counts[r] > limit) throw std::logic_error("generated too many cards of a rank");
    }
    auto [it, inserted] = unique.emplace(counts, expected_type);
    if (!inserted && it->second != expected_type) {
      throw std::logic_error("ambiguous generated action pattern");
    }
  };

  Counts empty{};

  // Singles, pairs, triples, bombs and rocket.
  for (int r = 0; r < kRanks; ++r) {
    Counts c = empty;
    c[r] = 1;
    add(c, kSingle);
  }
  for (int r = 0; r < 13; ++r) {
    Counts c = empty;
    c[r] = 2;
    add(c, kPair);
    c[r] = 3;
    add(c, kTriple);
    c[r] = 4;
    add(c, kBomb);
  }
  {
    Counts c = empty;
    c[13] = 1;
    c[14] = 1;
    add(c, kRocket);
  }

  // Triple with a single or a pair.
  for (int r = 0; r < 13; ++r) {
    for (int k = 0; k < kRanks; ++k) {
      if (k == r) continue;
      Counts c = empty;
      c[r] = 3;
      c[k] = 1;
      add(c, kTripleSingle);
    }
    for (int k = 0; k < 13; ++k) {
      if (k == r) continue;
      Counts c = empty;
      c[r] = 3;
      c[k] = 2;
      add(c, kTriplePair);
    }
  }

  // Straights, serial pairs, and bare serial triples.
  for (int length = 5; length <= 12; ++length) {
    for (int start = 0; start + length <= 12; ++start) {
      Counts c = empty;
      for (int r = start; r < start + length; ++r) c[r] = 1;
      add(c, kStraight);
    }
  }
  for (int length = 3; length <= 10; ++length) {
    for (int start = 0; start + length <= 12; ++start) {
      Counts c = empty;
      for (int r = start; r < start + length; ++r) c[r] = 2;
      add(c, kPairChain);
    }
  }
  for (int length = 2; length <= 6; ++length) {
    for (int start = 0; start + length <= 12; ++start) {
      Counts c = empty;
      for (int r = start; r < start + length; ++r) c[r] = 3;
      add(c, kTripleChain);
    }
  }

  // Airplane with single wings. Wings may be two cards of the same rank (used as
  // two separate singles, as in DouZero), but never three/four of one rank.
  for (int length = 2; length <= 5; ++length) {
    for (int start = 0; start + length <= 12; ++start) {
      Counts base = empty;
      for (int r = start; r < start + length; ++r) base[r] = 3;
      Counts cur = base;
      std::function<void(int, int)> dfs = [&](int rank, int remaining) {
        if (remaining == 0) {
          add(cur, kAirplaneSingles);
          return;
        }
        if (rank >= kRanks) return;
        if (rank >= start && rank < start + length) {
          dfs(rank + 1, remaining);
          return;
        }
        int cap = rank < 13 ? 2 : 1;
        for (int take = 0; take <= std::min(cap, remaining); ++take) {
          cur[rank] = base[rank] + static_cast<uint8_t>(take);
          dfs(rank + 1, remaining - take);
        }
        cur[rank] = base[rank];
      };
      dfs(0, length);
    }
  }

  // Airplane with pair wings (distinct pair ranks outside the triple run).
  for (int length = 2; length <= 4; ++length) {
    for (int start = 0; start + length <= 12; ++start) {
      Counts base = empty;
      for (int r = start; r < start + length; ++r) base[r] = 3;
      Counts cur = base;
      std::function<void(int, int)> choose = [&](int rank, int remaining) {
        if (remaining == 0) {
          add(cur, kAirplanePairs);
          return;
        }
        if (rank >= 13 || 13 - rank < remaining) return;
        if (rank >= start && rank < start + length) {
          choose(rank + 1, remaining);
          return;
        }
        cur[rank] = 2;
        choose(rank + 1, remaining - 1);
        cur[rank] = 0;
        choose(rank + 1, remaining);
      };
      choose(0, length);
    }
  }

  // Four with two single kickers (4+2 or 4+1+1).
  for (int four = 0; four < 13; ++four) {
    for (int pair = 0; pair < 13; ++pair) {
      if (pair == four) continue;
      Counts c = empty;
      c[four] = 4;
      c[pair] = 2;
      add(c, kFourTwoSingles);
    }
    for (int first = 0; first < kRanks; ++first) {
      if (first == four) continue;
      for (int second = first + 1; second < kRanks; ++second) {
        if (second == four) continue;
        Counts c = empty;
        c[four] = 4;
        c[first] += 1;
        c[second] += 1;
        add(c, kFourTwoSingles);
      }
    }
  }

  // Four with two pair kickers (4+2+2 or 4+4).
  for (int four = 0; four < 13; ++four) {
    for (int other_quad = four + 1; other_quad < 13; ++other_quad) {
      Counts c = empty;
      c[four] = 4;
      c[other_quad] = 4;
      add(c, kFourTwoPairs);
    }
  }
  for (int four = 0; four < 13; ++four) {
    for (int first = 0; first < 13; ++first) {
      if (first == four) continue;
      for (int second = first + 1; second < 13; ++second) {
        if (second == four) continue;
        Counts c = empty;
        c[four] = 4;
        c[first] = 2;
        c[second] = 2;
        add(c, kFourTwoPairs);
      }
    }
  }

  ActionTable table;
  table.counts_.push_back(empty);
  table.info_.push_back(MoveInfo{kPass, 0, 0});
  for (const auto& [counts, expected_type] : unique) {
    MoveInfo info = classify_move(counts);
    if (info.type != expected_type) {
      std::ostringstream message;
      message << "action table self-check failed: expected type "
              << static_cast<int>(expected_type) << " but classifier returned "
              << static_cast<int>(info.type);
      throw std::logic_error(message.str());
    }
    table.counts_.push_back(counts);
    table.info_.push_back(info);
  }
  if (table.counts_.size() <= 1 || table.counts_.size() > 65535) {
    throw std::logic_error("unsupported action table size");
  }
  return table;
}

void ActionTable::save(const std::string& path) const {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot open action table for writing: " + path);
  out.write(kMagic, sizeof(kMagic));
  write_u32(out, kFormatVersion);
  write_u32(out, static_cast<uint32_t>(counts_.size()));
  write_u32(out, static_cast<uint32_t>(kRanks));
  write_u32(out, 0);
  for (const auto& c : counts_) {
    out.write(reinterpret_cast<const char*>(c.data()), c.size());
  }
  if (!out) throw std::runtime_error("failed to write action table: " + path);
}

ActionTable ActionTable::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open action table: " + path);
  char magic[8];
  in.read(magic, sizeof(magic));
  if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    throw std::runtime_error("bad action table magic: " + path);
  }
  uint32_t version = read_u32(in);
  uint32_t count = read_u32(in);
  uint32_t width = read_u32(in);
  uint32_t reserved = read_u32(in);
  if (version != kFormatVersion || width != kRanks || reserved != 0 || count < 2 ||
      count > 65535) {
    throw std::runtime_error("unsupported action table header: " + path);
  }
  ActionTable table;
  table.counts_.resize(count);
  table.info_.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    in.read(reinterpret_cast<char*>(table.counts_[i].data()), kRanks);
    if (!in) throw std::runtime_error("truncated action table: " + path);
    table.info_[i] = classify_move(table.counts_[i]);
    if (i == 0) {
      if (table.info_[i].type != kPass) {
        throw std::runtime_error("action 0 must be PASS");
      }
    } else if (table.info_[i].type == kInvalidMove ||
               table.info_[i].type == kPass) {
      throw std::runtime_error("action table contains an invalid move");
    }
  }
  char extra;
  if (in.read(&extra, 1)) throw std::runtime_error("action table has trailing bytes");
  return table;
}

Counts last_move_counts(const GameState& state, const ActionTable& table) {
  if (state.last_player < 0) return Counts{};
  return table.counts(state.last_action);
}

MoveInfo last_move_info(const GameState& state, const ActionTable& table) {
  if (state.last_player < 0) return MoveInfo{kPass, 0, 0};
  return table.info(state.last_action);
}

bool beats(const MoveInfo& follower, const MoveInfo& incumbent) {
  if (follower.type == kPass || follower.type == kInvalidMove) return false;
  if (incumbent.type == kPass) return true;
  if (follower.type == kRocket) return true;
  if (incumbent.type == kRocket) return false;
  if (follower.type == kBomb) {
    if (incumbent.type == kBomb) return follower.main_rank > incumbent.main_rank;
    return true;
  }
  if (incumbent.type == kBomb) return false;
  if (follower.type != incumbent.type) return false;
  if (follower.chain_len != incumbent.chain_len) return false;
  return follower.main_rank > incumbent.main_rank;
}

std::vector<uint16_t> legal_actions(const GameState& state,
                                    const ActionTable& table) {
  std::vector<uint16_t> legal;
  legal.reserve(64);
  int position = state.current;
  if (state.last_player >= 0) legal.push_back(0);  // PASS
  MoveInfo incumbent = last_move_info(state, table);
  for (uint16_t action = 1; action < table.size(); ++action) {
    const Counts& move = table.counts(action);
    bool fits = true;
    for (int r = 0; r < kRanks; ++r) {
      if (move[r] > state.hands[position][r]) {
        fits = false;
        break;
      }
    }
    if (!fits) continue;
    if (state.last_player >= 0 && !beats(table.info(action), incumbent)) continue;
    legal.push_back(action);
  }
  return legal;
}

GameState apply_action(const GameState& state, uint16_t action,
                       const ActionTable& table) {
  GameState next = state;
  int position = state.current;
  const MoveInfo& info = table.info(action);

  if (info.type == kPass) {
    int next_pos = next_player(position);
    next.current = static_cast<uint8_t>(next_pos);
    if (next.last_player == next_pos) {
      // Both opponents passed: the last player to have played now leads again.
      next.last_player = -1;
      next.last_action = 0;
    }
    return next;
  }

  const Counts& move = table.counts(action);
  for (int r = 0; r < kRanks; ++r) {
    if (move[r] > next.hands[position][r]) {
      throw std::logic_error("apply_action received an action not in hand");
    }
    next.hands[position][r] =
        static_cast<uint8_t>(next.hands[position][r] - move[r]);
  }
  if (info.type == kBomb || info.type == kRocket) ++next.bombs;
  if (position == 0) {
    ++next.landlord_plays;
  } else {
    ++next.farmer_plays;
  }
  next.last_action = action;
  next.last_player = static_cast<int8_t>(position);

  if (card_count(next.hands[position]) == 0) {
    next.over = true;
    next.winner_team = static_cast<int8_t>(team_of(position));
    return next;
  }
  next.current = static_cast<uint8_t>(next_player(position));
  return next;
}

GameState deal_game(std::mt19937_64& rng) {
  std::array<uint8_t, 54> deck{};
  int write = 0;
  for (int rank = 0; rank < 13; ++rank) {
    for (int copy = 0; copy < 4; ++copy) deck[write++] = static_cast<uint8_t>(rank);
  }
  deck[write++] = 13;  // small joker
  deck[write++] = 14;  // big joker
  std::shuffle(deck.begin(), deck.end(), rng);

  std::array<Counts, 3> seats{};
  for (int i = 0; i < 51; ++i) {
    seats[static_cast<size_t>(i / 17)][deck[i]]++;
  }
  Counts bottom{};
  for (int i = 51; i < 54; ++i) bottom[deck[i]]++;

  int landlord_seat = static_cast<int>(rng() % 3);
  GameState state;
  // Role 0 = landlord, role 1 = landlord_down (next), role 2 = landlord_up.
  for (int role = 0; role < 3; ++role) {
    state.hands[role] = seats[static_cast<size_t>((landlord_seat + role) % 3)];
  }
  for (int r = 0; r < kRanks; ++r) state.hands[0][r] += bottom[r];
  state.bottom = bottom;
  state.current = 0;
  state.last_player = -1;
  state.last_action = 0;
  state.bombs = 0;
  state.landlord_plays = 0;
  state.farmer_plays = 0;
  state.auction_multiplier = 1;
  state.over = false;
  state.winner_team = -1;
  return state;
}

uint8_t final_stake_multiplier(const GameState& state) {
  unsigned long long stakes =
      (1ULL << std::min<unsigned>(state.bombs, 20)) *
      std::max<unsigned>(state.auction_multiplier, 1);
  if (state.winner_team == 0 && state.farmer_plays == 0) stakes *= 2;  // spring
  if (state.winner_team == 1 && state.landlord_plays == 1) stakes *= 2; // anti-spring
  return static_cast<uint8_t>(std::min<unsigned long long>(stakes, 255));
}

}  // namespace sakuradou
