#include "engine.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include "auction.hpp"
#include "model.hpp"
#include "search.hpp"

namespace sakuradou {
namespace {

namespace fs = std::filesystem;

const std::string& required(const Args& args, const std::string& key) {
  auto it = args.find(key);
  if (it == args.end() || it->second.empty()) {
    throw std::runtime_error("missing required argument --" + key);
  }
  return it->second;
}

long long int_arg(const Args& args, const std::string& key, long long minimum,
                  long long maximum) {
  const std::string& raw = required(args, key);
  size_t consumed = 0;
  long long value;
  try {
    value = std::stoll(raw, &consumed);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid integer for --" + key + ": " + raw);
  }
  if (consumed != raw.size() || value < minimum || value > maximum) {
    throw std::runtime_error("out-of-range integer for --" + key + ": " + raw);
  }
  return value;
}

uint64_t uint_arg(const Args& args, const std::string& key) {
  const std::string& raw = required(args, key);
  size_t consumed = 0;
  unsigned long long value;
  try {
    value = std::stoull(raw, &consumed);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid unsigned integer for --" + key + ": " + raw);
  }
  if (consumed != raw.size()) {
    throw std::runtime_error("invalid unsigned integer for --" + key + ": " + raw);
  }
  return static_cast<uint64_t>(value);
}

double double_arg(const Args& args, const std::string& key, double minimum,
                  double maximum) {
  const std::string& raw = required(args, key);
  size_t consumed = 0;
  double value;
  try {
    value = std::stod(raw, &consumed);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid number for --" + key + ": " + raw);
  }
  if (consumed != raw.size() || !std::isfinite(value) || value < minimum ||
      value > maximum) {
    throw std::runtime_error("out-of-range number for --" + key + ": " + raw);
  }
  return value;
}

std::string now_local() {
  std::time_t now = std::time(nullptr);
  std::tm tm{};
  localtime_r(&now, &tm);
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", &tm);
  return std::string(buffer);
}

std::string shard_stem(const std::string& prefix, int index) {
  std::ostringstream stream;
  stream << prefix << "-shard-" << std::setw(5) << std::setfill('0') << index;
  return stream.str();
}

SampleRecord make_record(const GameState& state, uint16_t action,
                         uint64_t game_id, const ActionTable& table) {
  SampleRecord record;
  record.hands = state.hands;
  record.bottom = state.bottom;
  record.current = state.current;
  record.position = state.current;
  record.last_player =
      state.last_player < 0 ? 255 : static_cast<uint8_t>(state.last_player);
  record.last = last_move_counts(state, table);
  MoveInfo info = last_move_info(state, table);
  record.last_type = info.type;
  record.last_len = info.chain_len;
  record.last_main = info.main_rank;
  record.bombs = state.bombs;
  record.action = action;
  record.game_id = game_id;
  return record;
}

class ShardWriter {
 public:
  ShardWriter(std::string out_dir, std::string prefix, int games_per_shard,
              const SearchConfig& search)
      : out_dir_(std::move(out_dir)),
        prefix_(std::move(prefix)),
        games_per_shard_(games_per_shard),
        search_(search) {
    fs::create_directories(out_dir_);
  }

  ~ShardWriter() {
    try {
      finish();
    } catch (...) {
    }
  }

  void add_game(const std::vector<SampleRecord>& samples, uint64_t game_id) {
    (void)game_id;
    if (!out_.is_open() ||
        shard_games_ >= static_cast<size_t>(games_per_shard_)) {
      if (out_.is_open()) close_current();
      open_current();
    }
    for (const SampleRecord& record : samples) {
      auto bytes = serialize_record(record);
      out_.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
      if (!out_) throw std::runtime_error("failed to write shard data");
      ++shard_samples_;
    }
    ++shard_games_;
  }

  void finish() {
    if (out_.is_open()) close_current();
  }

  size_t total_samples() const { return total_samples_; }
  size_t total_games() const { return total_games_; }
  size_t total_shards() const { return total_shards_; }

 private:
  void open_current() {
    current_stem_ = shard_stem(prefix_, next_index_);
    current_file_ = current_stem_ + ".sds";
    std::string path = (fs::path(out_dir_) / current_file_).string();
    out_.open(path, std::ios::binary | std::ios::trunc);
    if (!out_) throw std::runtime_error("cannot open shard for writing: " + path);
    shard_games_ = 0;
    shard_samples_ = 0;
  }

  void write_sidecar() {
    std::string stem = shard_stem(prefix_, next_index_);
    fs::path sidecar = fs::path(out_dir_) / (stem + ".json");
    std::ofstream meta(sidecar);
    if (!meta) throw std::runtime_error("cannot write shard sidecar: " +
                                       sidecar.string());
    meta << "{\n"
         << "  \"format\": \"sds-v1\",\n"
         << "  \"record_bytes\": " << kRecordBytes << ",\n"
         << "  \"num_samples\": " << shard_samples_ << ",\n"
         << "  \"num_games\": " << shard_games_ << ",\n"
         << "  \"shard_file\": \"" << json_escape(current_file_) << "\",\n"
         << "  \"shard_index\": " << next_index_ << ",\n"
         << "  \"games_per_shard\": " << games_per_shard_ << ",\n"
         << "  \"worker_prefix\": \"" << json_escape(prefix_) << "\",\n"
         << "  \"search\": {\"depth\": " << search_.depth
         << ", \"top_k\": " << search_.top_k
         << ", \"search_weight\": " << std::setprecision(9)
         << search_.search_weight << ", \"epsilon\": " << search_.epsilon
         << "},\n"
         << "  \"created_at\": \"" << now_local() << "\"\n"
         << "}\n";
    if (!meta) throw std::runtime_error("failed to finish shard sidecar");
  }

  void close_current() {
    out_.flush();
    out_.close();
    if (!out_) throw std::runtime_error("failed to close shard data");
    if (shard_games_ > 0) {
      write_sidecar();
      total_samples_ += shard_samples_;
      total_games_ += shard_games_;
      ++total_shards_;
    }
    ++next_index_;
    shard_games_ = 0;
    shard_samples_ = 0;
  }

  std::string out_dir_;
  std::string prefix_;
  int games_per_shard_;
  SearchConfig search_;
  std::ofstream out_;
  std::string current_file_;
  std::string current_stem_;
  int next_index_ = 0;
  size_t shard_games_ = 0;
  size_t shard_samples_ = 0;
  size_t total_samples_ = 0;
  size_t total_games_ = 0;
  size_t total_shards_ = 0;
};

class BidShardWriter {
 public:
  BidShardWriter(std::string out_dir, std::string prefix, BiddingMode mode)
      : out_dir_(std::move(out_dir)),
        prefix_(std::move(prefix)),
        mode_(mode) {
    fs::create_directories(out_dir_);
    current_file_ = prefix_ + "-bid.sds";
    sidecar_file_ = prefix_ + "-bid.json";
    out_.open((fs::path(out_dir_) / current_file_).string(),
              std::ios::binary | std::ios::trunc);
    if (!out_) throw std::runtime_error("cannot open bid shard for writing");
  }

  ~BidShardWriter() {
    try {
      finish();
    } catch (...) {
    }
  }

  void add_game(const std::vector<BidRecord>& samples) {
    if (samples.empty()) throw std::runtime_error("successful game has no bid records");
    for (const BidRecord& record : samples) {
      auto bytes = serialize_bid_record(record);
      out_.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
      if (!out_) throw std::runtime_error("failed to write bid shard data");
      ++shard_samples_;
    }
    ++shard_games_;
  }

  void finish() {
    if (finished_) return;
    out_.flush();
    out_.close();
    if (!out_) throw std::runtime_error("failed to close bid shard data");
    fs::path sidecar = fs::path(out_dir_) / sidecar_file_;
    std::ofstream meta(sidecar);
    if (!meta) throw std::runtime_error("cannot write bid sidecar: " + sidecar.string());
    meta << "{\n"
         << "  \"format\": \"bds-v1\",\n"
         << "  \"record_bytes\": " << kBidRecordBytes << ",\n"
         << "  \"num_samples\": " << shard_samples_ << ",\n"
         << "  \"num_games\": " << shard_games_ << ",\n"
         << "  \"shard_file\": \"" << json_escape(current_file_) << "\",\n"
         << "  \"worker_prefix\": \"" << json_escape(prefix_) << "\",\n"
         << "  \"bidding_mode\": \"" << bidding_mode_name(mode_) << "\",\n"
         << "  \"created_at\": \"" << now_local() << "\"\n"
         << "}\n";
    if (!meta) throw std::runtime_error("failed to finish bid shard sidecar");
    finished_ = true;
  }

  size_t total_samples() const { return shard_samples_; }

 private:
  std::string out_dir_;
  std::string prefix_;
  BiddingMode mode_;
  std::ofstream out_;
  std::string current_file_;
  std::string sidecar_file_;
  size_t shard_samples_ = 0;
  size_t shard_games_ = 0;
  bool finished_ = false;
};

struct AuctionOutcome {
  GameState game;
  uint8_t landlord_seat = 255;
  int redeals = 0;
  std::array<Counts, kPlayers> seat_hands{};
  Counts bottom{};
  uint8_t first_bidder = 0;
  uint8_t robs = 0;
  uint8_t highest_score = 0;
  std::vector<BidRecord> bid_records;
  std::vector<float> bid_win_probs;
};

const char* bid_action_name(uint8_t action) {
  switch (action) {
    case kBidPass:
      return "PASS";
    case kBidCall:
      return "CALL";
    case kBidRob:
      return "ROB";
    case kBidOne:
      return "BID1";
    case kBidTwo:
      return "BID2";
    case kBidThree:
      return "BID3";
    default:
      return "UNKNOWN";
  }
}

const char* role_name(int role) {
  switch (role) {
    case 0:
      return "landlord";
    case 1:
      return "landlord_down";
    case 2:
      return "landlord_up";
    default:
      return "unknown";
  }
}

const char* rank_name(int rank) {
  static const char* names[kRanks] = {"3", "4", "5", "6", "7", "8", "9",
                                      "10", "J", "Q", "K", "A", "2", "SJ", "BJ"};
  return rank >= 0 && rank < kRanks ? names[rank] : "?";
}

std::string cards_json(const Counts& counts) {
  std::ostringstream out;
  out << "[";
  bool first = true;
  for (int rank = 0; rank < kRanks; ++rank) {
    for (int copy = 0; copy < counts[rank]; ++copy) {
      if (!first) out << ", ";
      first = false;
      out << "\"" << rank_name(rank) << "\"";
    }
  }
  out << "]";
  return out.str();
}

struct PlayReplayStep {
  uint16_t action = 0;
  uint8_t role = 0;
  uint8_t seat = 0;
  float win_probability = 0.5f;
  uint8_t search_depth = 0;
  bool search_applied = false;
};

// All workers append complete game JSON lines to one shared file. O_APPEND
// places each write at EOF and flock keeps a line contiguous across processes,
// so `tail -f` sees a new inspectable game as soon as it finishes.
class StreamingReplayWriter {
 public:
  explicit StreamingReplayWriter(const std::string& path) {
    fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd_ < 0) {
      throw std::runtime_error("cannot open streaming replay file: " + path);
    }
  }

  ~StreamingReplayWriter() {
    try {
      finish();
    } catch (...) {
    }
  }

  void add_game(const std::string& line) {
    std::string data = line;
    data.push_back('\n');
    if (::flock(fd_, LOCK_EX) != 0) {
      throw std::runtime_error("cannot lock streaming replay file");
    }
    size_t offset = 0;
    int write_error = 0;
    while (offset < data.size()) {
      ssize_t written = ::write(fd_, data.data() + offset, data.size() - offset);
      if (written < 0) {
        if (errno == EINTR) continue;
        write_error = errno;
        break;
      }
      offset += static_cast<size_t>(written);
    }
    ::flock(fd_, LOCK_UN);
    if (write_error != 0) {
      throw std::runtime_error("failed to append streaming replay line");
    }
    ++games_;
  }

  void finish() {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  size_t total_games() const { return games_; }

 private:
  int fd_ = -1;
  size_t games_ = 0;
};

std::string build_replay_line(int round_number, int game_index,
                              uint64_t game_id, uint64_t seed,
                              const std::string& worker, BiddingMode mode,
                              const AuctionOutcome& outcome,
                              const std::vector<PlayReplayStep>& play_steps,
                              const GameState& final_state,
                              const ActionTable& table) {
  const int landlord = outcome.landlord_seat;
  const int winner_team = final_state.winner_team;
  std::ostringstream out;
  out << std::setprecision(9);
  out << "{\"format\": \"sakuradou-replay-v1\""
      << ", \"round\": " << round_number
      << ", \"worker\": \"" << json_escape(worker) << "\""
      << ", \"game_index\": " << game_index
      << ", \"game_id\": " << game_id
      << ", \"seed\": " << seed
      << ", \"bidding_mode\": \"" << bidding_mode_name(mode) << "\""
      << ", \"first_bidder\": " << static_cast<int>(outcome.first_bidder)
      << ", \"landlord_seat\": " << landlord
      << ", \"redeals\": " << outcome.redeals
      << ", \"deal\": {\"seats\": [";
  for (int seat = 0; seat < kPlayers; ++seat) {
    if (seat) out << ", ";
    out << cards_json(outcome.seat_hands[seat]);
  }
  out << "], \"bottom\": " << cards_json(outcome.bottom) << "}"
      << ", \"auction\": {\"robs\": " << static_cast<int>(outcome.robs)
      << ", \"highest_score\": " << static_cast<int>(outcome.highest_score)
      << ", \"auction_multiplier\": "
      << static_cast<int>(final_state.auction_multiplier) << "}"
      << ", \"result\": {\"winner_team\": " << winner_team
      << ", \"landlord_won\": " << (winner_team == 0 ? "true" : "false")
      << ", \"winner_seats\": [";
  bool first_winner = true;
  for (int seat = 0; seat < kPlayers; ++seat) {
    int team = seat == landlord ? 0 : 1;
    if (team == winner_team) {
      if (!first_winner) out << ", ";
      first_winner = false;
      out << seat;
    }
  }
  out << "], \"bombs\": " << static_cast<int>(final_state.bombs)
      << ", \"stake_multiplier\": "
      << static_cast<int>(final_stake_multiplier(final_state))
      << ", \"card_steps\": " << play_steps.size()
      << ", \"bid_steps\": " << outcome.bid_records.size() << "}"
      << ", \"decision_steps\": [";
  int index = 0;
  bool first_step = true;
  for (size_t i = 0; i < outcome.bid_records.size(); ++i) {
    const BidRecord& record = outcome.bid_records[i];
    float probability = outcome.bid_win_probs.at(i);
    int team = record.seat == landlord ? 0 : 1;
    if (!first_step) out << ", ";
    first_step = false;
    out << "{\"index\": " << index++
        << ", \"phase\": \"bid\""
        << ", \"actor_seat\": " << static_cast<int>(record.seat)
        << ", \"actor_role\": null"
        << ", \"action\": \"" << bid_action_name(record.action) << "\""
        << ", \"action_id\": " << static_cast<int>(record.action)
        << ", \"win_prob_actor\": " << probability
        << ", \"win_prob_other\": " << (1.0f - probability)
        << ", \"landlord_win_prob\": null"
        << ", \"farmers_win_prob\": null"
        << ", \"search_depth\": 0"
        << ", \"search_applied\": false"
        << ", \"actual_actor_team\": "
        << (team == 0 ? "\"landlord\"" : "\"farmers\"")
        << ", \"actor_won\": " << (team == winner_team ? "true" : "false") << "}";
  }
  for (const PlayReplayStep& step : play_steps) {
    float probability = std::max(0.0f, std::min(1.0f, step.win_probability));
    int team = team_of(step.role);
    float landlord_probability = step.role == 0 ? probability : 1.0f - probability;
    if (!first_step) out << ", ";
    first_step = false;
    out << "{\"index\": " << index++
        << ", \"phase\": \"play\""
        << ", \"actor_seat\": " << static_cast<int>(step.seat)
        << ", \"actor_role\": \"" << role_name(step.role) << "\""
        << ", \"action\": " << cards_json(table.counts(step.action))
        << ", \"action_id\": " << static_cast<int>(step.action)
        << ", \"win_prob_actor\": " << probability
        << ", \"win_prob_other\": " << (1.0f - probability)
        << ", \"landlord_win_prob\": " << landlord_probability
        << ", \"farmers_win_prob\": " << (1.0f - landlord_probability)
        << ", \"search_depth\": " << static_cast<int>(step.search_depth)
        << ", \"search_applied\": " << (step.search_applied ? "true" : "false")
        << ", \"actual_actor_team\": "
        << (team == 0 ? "\"landlord\"" : "\"farmers\"")
        << ", \"actor_won\": " << (team == winner_team ? "true" : "false") << "}";
  }
  out << "]}";
  return out.str();
}

struct BidChoice {
  uint8_t action = 0;
  float win_probability = 0.5f;
};

BidChoice choose_bid_action(const AuctionState& auction,
                            const std::vector<uint8_t>& legal,
                            std::mt19937_64& rng, double epsilon,
                            PolicySelector& selector) {
  if (legal.empty()) throw std::runtime_error("auction has no legal actions");
  std::vector<float> rank;
  std::vector<float> global;
  encode_bid_features(auction, rank, global);
  PolicyBundle& model = selector(auction.current);
  PolicyEvaluation evaluation = model.evaluate_bid(rank, global);
  std::vector<float> q = std::move(evaluation.q);
  if (epsilon > 0.0) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    if (unit(rng) < epsilon) {
      std::uniform_int_distribution<size_t> pick(0, legal.size() - 1);
      return BidChoice{legal[pick(rng)], evaluation.win_probability};
    }
  }
  uint8_t best_action = legal.front();
  float best_q = q[best_action];
  for (uint8_t action : legal) {
    if (q[action] > best_q) {
      best_q = q[action];
      best_action = action;
    }
  }
  return BidChoice{best_action, evaluation.win_probability};
}

AuctionOutcome run_auction(BiddingMode mode, std::mt19937_64& rng,
                           PolicySelector& bid_selector, double epsilon) {
  for (int redeals = 0; redeals <= 1000; ++redeals) {
    AuctionState auction = deal_auction(rng, mode);
    std::vector<BidRecord> records;
    records.reserve(3);
    std::vector<float> win_probs;
    win_probs.reserve(3);
    int auction_steps = 0;
    while (!auction.done) {
      std::vector<uint8_t> legal = legal_bid_actions(auction);
      BidChoice choice =
          choose_bid_action(auction, legal, rng, epsilon, bid_selector);
      records.push_back(make_bid_record(auction, choice.action));
      win_probs.push_back(choice.win_probability);
      apply_bid_action(auction, choice.action);
      if (++auction_steps > 6) throw std::runtime_error("auction exceeded 6 actions");
    }
    if (auction.success) {
      AuctionOutcome outcome;
      outcome.game = finalize_auction(auction);
      outcome.landlord_seat = auction.landlord_seat;
      outcome.redeals = redeals;
      outcome.seat_hands = auction.hands;
      outcome.bottom = auction.bottom;
      outcome.first_bidder = auction.first_bidder;
      outcome.robs = auction.robs;
      outcome.highest_score = auction.highest_score;
      outcome.bid_records = std::move(records);
      outcome.bid_win_probs = std::move(win_probs);
      return outcome;
    }
  }
  throw std::runtime_error(
      "auction failed (all players passed) more than 1000 times in a row; "
      "check the bidding policy for an all-pass bias");
}

}  // namespace

int run_selfplay(const Args& args) {
  const int games = static_cast<int>(int_arg(args, "games", 1, 100000000));
  const int games_per_shard =
      static_cast<int>(int_arg(args, "games-per-shard", 1, games));
  const int threads = static_cast<int>(int_arg(args, "threads", 1, 128));
  const uint64_t seed_base = uint_arg(args, "seed-base");
  const uint64_t game_id_base = uint_arg(args, "game-id-base");
  const std::string prefix = required(args, "shard-prefix");
  const int round_number =
      static_cast<int>(int_arg(args, "round-number", 1, 1000000000));
  const std::string out_dir = required(args, "out");
  const std::string action_table_path = required(args, "action-table");
  const BiddingMode bidding_mode = parse_bidding_mode(required(args, "mode"));
  const double bid_epsilon = double_arg(args, "bid-epsilon", 0.0, 1.0);
  const SearchConfig search{
      static_cast<int>(int_arg(args, "depth", 0, 6)),
      static_cast<int>(int_arg(args, "top-k", 1, 64)),
      double_arg(args, "search-weight", 0.0, 1.0),
      double_arg(args, "epsilon", 0.0, 1.0),
  };

  ActionTable table = ActionTable::load(action_table_path);
  PolicyBundle policy(required(args, "weights"), static_cast<int>(table.size()),
                      threads);
  NeuralSearch chooser(table, search);
  PolicySelector selector = [&policy](int) -> PolicyBundle& { return policy; };
  ShardWriter writer(out_dir, prefix, games_per_shard, search);
  BidShardWriter bid_writer(out_dir, prefix, bidding_mode);
  StreamingReplayWriter replay_writer(required(args, "replay-file"));

  size_t total_samples = 0;
  size_t total_bids = 0;
  for (int game_index = 0; game_index < games; ++game_index) {
    uint64_t seed = seed_base + static_cast<uint64_t>(game_index);
    uint64_t game_id = game_id_base + static_cast<uint64_t>(game_index);
    std::mt19937_64 rng(seed);
    AuctionOutcome outcome =
        run_auction(bidding_mode, rng, selector, bid_epsilon);
    GameState state = outcome.game;
    std::vector<SampleRecord> samples;
    std::vector<PlayReplayStep> play_steps;
    samples.reserve(48);
    play_steps.reserve(48);
    int steps = 0;
    while (!state.over) {
      std::vector<uint16_t> legal = legal_actions(state, table);
      SearchChoice choice = chooser.choose(state, legal, rng, selector);
      uint16_t action = choice.action;
      play_steps.push_back(PlayReplayStep{
          action, state.current,
          static_cast<uint8_t>((outcome.landlord_seat + state.current) % 3),
          choice.win_probability, choice.search_depth, choice.search_applied});
      samples.push_back(make_record(state, action, game_id, table));
      state = apply_action(state, action, table);
      ++steps;
      if (steps > 1000) throw std::runtime_error("game exceeded 1000 actions");
    }
    uint8_t multiplier = final_stake_multiplier(state);
    for (SampleRecord& record : samples) {
      record.result = team_of(record.position) == state.winner_team ? 1 : -1;
      record.multiplier = multiplier;
    }
    for (BidRecord& record : outcome.bid_records) {
      int team = record.seat == outcome.landlord_seat ? 0 : 1;
      record.result = team == state.winner_team ? 1 : -1;
      record.multiplier = multiplier;
      record.game_id = game_id;
    }
    writer.add_game(samples, game_id);
    bid_writer.add_game(outcome.bid_records);
    replay_writer.add_game(build_replay_line(
        round_number, game_index, game_id, seed, prefix, bidding_mode, outcome,
        play_steps, state, table));
    total_samples += samples.size();
    total_bids += outcome.bid_records.size();
    std::cout << "GAME {\"worker\": \"" << json_escape(prefix)
              << "\", \"game_index\": " << game_index
              << ", \"game_id\": " << game_id << ", \"seed\": " << seed
              << ", \"winner_team\": " << static_cast<int>(state.winner_team)
              << ", \"landlord_win\": "
              << (state.winner_team == 0 ? "true" : "false")
              << ", \"landlord_seat\": " << static_cast<int>(outcome.landlord_seat)
              << ", \"redeals\": " << outcome.redeals
              << ", \"auction_multiplier\": "
              << static_cast<int>(state.auction_multiplier)
              << ", \"steps\": " << steps
              << ", \"bombs\": " << static_cast<int>(state.bombs)
              << ", \"samples\": " << samples.size()
              << ", \"bid_samples\": " << outcome.bid_records.size() << "}\n";
  }
  writer.finish();
  bid_writer.finish();
  replay_writer.finish();
  std::cout << "SUMMARY {\"games\": " << games
            << ", \"samples\": " << writer.total_samples()
            << ", \"shards\": " << writer.total_shards()
            << ", \"bid_samples\": " << bid_writer.total_samples()
            << ", \"samples_this_worker\": " << total_samples
            << ", \"bids_this_worker\": " << total_bids
            << ", \"replay_games\": " << replay_writer.total_games() << "}\n";
  return 0;
}

int run_gate(const Args& args) {
  const int games = static_cast<int>(int_arg(args, "games", 3, 100000000));
  if (games % 3 != 0) throw std::runtime_error("gate --games must be divisible by 3");
  const int threads = static_cast<int>(int_arg(args, "threads", 1, 128));
  const uint64_t seed_base = uint_arg(args, "seed-base");
  const uint64_t block_start = uint_arg(args, "block-start");
  const BiddingMode bidding_mode = parse_bidding_mode(required(args, "mode"));
  const double bid_epsilon = double_arg(args, "bid-epsilon", 0.0, 1.0);
  const SearchConfig search{
      static_cast<int>(int_arg(args, "depth", 0, 6)),
      static_cast<int>(int_arg(args, "top-k", 1, 64)),
      double_arg(args, "search-weight", 0.0, 1.0),
      0.0,
  };
  ActionTable table = ActionTable::load(required(args, "action-table"));
  PolicyBundle best(required(args, "best"), static_cast<int>(table.size()), threads);
  PolicyBundle candidate(required(args, "candidate"),
                         static_cast<int>(table.size()), threads);
  NeuralSearch chooser(table, search);

  const int blocks = games / 3;
  long long wins[3] = {0, 0, 0};
  long long played[3] = {0, 0, 0};
  long long candidate_wins = 0;
  for (int block = 0; block < blocks; ++block) {
    uint64_t seed = seed_base + static_cast<uint64_t>(block);
    for (int candidate_seat = 0; candidate_seat < 3; ++candidate_seat) {
      std::mt19937_64 rng(seed);
      PolicySelector bid_selector =
          [&](int seat) -> PolicyBundle& {
        return seat == candidate_seat ? candidate : best;
      };
      AuctionOutcome outcome =
          run_auction(bidding_mode, rng, bid_selector, bid_epsilon);
      GameState state = outcome.game;
      int candidate_role = seat_to_role(outcome.landlord_seat, candidate_seat);
      PolicySelector card_selector =
          [&](int role) -> PolicyBundle& {
        return role == candidate_role ? candidate : best;
      };
      int steps = 0;
      while (!state.over) {
        std::vector<uint16_t> legal = legal_actions(state, table);
        SearchChoice choice = chooser.choose(state, legal, rng, card_selector);
        state = apply_action(state, choice.action, table);
        ++steps;
        if (steps > 1000) throw std::runtime_error("game exceeded 1000 actions");
      }
      bool candidate_win = team_of(candidate_role) == state.winner_team;
      uint64_t game_index =
          (block_start + static_cast<uint64_t>(block)) * 3 +
          static_cast<uint64_t>(candidate_seat);
      ++played[candidate_seat];
      if (candidate_win) {
        ++wins[candidate_seat];
        ++candidate_wins;
      }
      std::cout << "GAME {\"game_index\": " << game_index
                << ", \"seed\": " << seed
                << ", \"candidate_seat\": " << candidate_seat
                << ", \"candidate_role\": " << candidate_role
                << ", \"landlord_seat\": "
                << static_cast<int>(outcome.landlord_seat)
                << ", \"candidate_win\": " << (candidate_win ? "true" : "false")
                << ", \"winner_team\": " << static_cast<int>(state.winner_team)
                << ", \"redeals\": " << outcome.redeals
                << ", \"auction_multiplier\": "
                << static_cast<int>(state.auction_multiplier)
                << ", \"steps\": " << steps
                << ", \"bombs\": " << static_cast<int>(state.bombs) << "}\n";
    }
  }
  std::cout << "SUMMARY {\"games\": " << games
            << ", \"candidate_wins\": " << candidate_wins
            << ", \"candidate_win_rate\": " << std::setprecision(9)
            << (static_cast<double>(candidate_wins) / games)
            << ", \"seat_wins\": [" << wins[0] << ", " << wins[1] << ", "
            << wins[2] << "]"
            << ", \"seat_games\": [" << played[0] << ", " << played[1] << ", "
            << played[2] << "]}\n";
  return 0;
}

}  // namespace sakuradou
