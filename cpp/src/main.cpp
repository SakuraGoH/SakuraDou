#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.hpp"
#include "auction.hpp"
#include "features.hpp"
#include "rules.hpp"

namespace sakuradou {

std::string json_escape(const std::string& text) {
  std::ostringstream stream;
  for (unsigned char ch : text) {
    switch (ch) {
      case '"':
        stream << "\\\"";
        break;
      case '\\':
        stream << "\\\\";
        break;
      case '\n':
        stream << "\\n";
        break;
      case '\r':
        stream << "\\r";
        break;
      case '\t':
        stream << "\\t";
        break;
      default:
        if (ch < 0x20) {
          stream << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                 << static_cast<int>(ch) << std::dec;
        } else {
          stream << static_cast<char>(ch);
        }
    }
  }
  return stream.str();
}

std::string hex_decode(const std::string& hex) {
  if (hex.size() % 2 != 0) throw std::runtime_error("hex string has odd length");
  auto nibble = [](char ch) -> int {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    throw std::runtime_error("invalid hex character");
  };
  std::string bytes;
  bytes.resize(hex.size() / 2);
  for (size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<char>((nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1]));
  }
  return bytes;
}

}  // namespace sakuradou

namespace {

using sakuradou::ActionTable;
using sakuradou::Args;
using sakuradou::SampleRecord;

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 2; i < argc; ++i) {
    std::string key = argv[i];
    if (key.size() < 3 || key[0] != '-' || key[1] != '-') {
      throw std::runtime_error("expected --key value, got: " + key);
    }
    if (i + 1 >= argc) throw std::runtime_error("missing value for " + key);
    args[key.substr(2)] = argv[++i];
  }
  return args;
}

const std::string& need(const Args& args, const std::string& key) {
  auto it = args.find(key);
  if (it == args.end() || it->second.empty()) {
    throw std::runtime_error("missing required argument --" + key);
  }
  return it->second;
}

int command_action_table(const Args& args) {
  const std::string output = need(args, "output");
  namespace fs = std::filesystem;
  if (output.size() > 4 && output.substr(output.size() - 4) == ".tmp") {
    throw std::runtime_error("action table output must not end in .tmp");
  }
  if (fs::exists(output) && fs::is_directory(output)) {
    throw std::runtime_error("action table output is a directory");
  }
  ActionTable table = ActionTable::build();
  std::string temporary = output + ".tmp";
  table.save(temporary);
  fs::rename(temporary, output);
  std::cout << "ACTION_TABLE {\"format\": \"SDSA1\", \"version\": 1, "
               "\"action_count\": "
            << table.size() << ", \"record_rank_width\": 15, \"path\": \""
            << sakuradou::json_escape(output) << "\"}\n";
  return 0;
}

int command_dump_features(const Args& args) {
  std::string bytes = sakuradou::hex_decode(need(args, "state-hex"));
  if (bytes.size() != sakuradou::kRecordBytes) {
    throw std::runtime_error("dump-features expects exactly 96 state bytes");
  }
  SampleRecord record = sakuradou::deserialize_record(
      reinterpret_cast<const uint8_t*>(bytes.data()));
  std::vector<float> rank;
  std::vector<float> global;
  sakuradou::encode_features(record, rank, global);
  std::cout << std::setprecision(9);
  std::cout << "{\"rank_features\": [";
  for (size_t i = 0; i < rank.size(); ++i) {
    if (i) std::cout << ", ";
    std::cout << rank[i];
  }
  std::cout << "], \"global_features\": [";
  for (size_t i = 0; i < global.size(); ++i) {
    if (i) std::cout << ", ";
    std::cout << global[i];
  }
  std::cout << "]}\n";
  return 0;
}

int command_dump_bid_features(const Args& args) {
  std::string bytes = sakuradou::hex_decode(need(args, "record-hex"));
  if (bytes.size() != sakuradou::kBidRecordBytes) {
    throw std::runtime_error("dump-bid-features expects exactly 64 record bytes");
  }
  sakuradou::BidRecord record = sakuradou::deserialize_bid_record(
      reinterpret_cast<const uint8_t*>(bytes.data()));
  std::vector<float> rank;
  std::vector<float> global;
  sakuradou::encode_bid_features(record, rank, global);
  std::cout << std::setprecision(9);
  std::cout << "{\"rank_features\": [";
  for (size_t i = 0; i < rank.size(); ++i) {
    if (i) std::cout << ", ";
    std::cout << rank[i];
  }
  std::cout << "], \"global_features\": [";
  for (size_t i = 0; i < global.size(); ++i) {
    if (i) std::cout << ", ";
    std::cout << global[i];
  }
  std::cout << "]}\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::cout.setf(std::ios::unitbuf);
  try {
    if (argc < 2) {
      throw std::runtime_error(
          "usage: sakuradou_engine <action-table|dump-features|dump-bid-features|selfplay|gate> "
          "[--key value ...]");
    }
    const std::string command = argv[1];
    Args args = parse_args(argc, argv);
    if (command == "action-table") return command_action_table(args);
    if (command == "dump-features") return command_dump_features(args);
    if (command == "dump-bid-features") return command_dump_bid_features(args);
    if (command == "selfplay") return sakuradou::run_selfplay(args);
    if (command == "gate") return sakuradou::run_gate(args);
    throw std::runtime_error("unknown command: " + command);
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << "\n";
    return 1;
  }
}
