#pragma once

#include <string>
#include <unordered_map>

#include "features.hpp"
#include "rules.hpp"

namespace sakuradou {

using Args = std::unordered_map<std::string, std::string>;

int run_selfplay(const Args& args);
int run_gate(const Args& args);

std::string json_escape(const std::string& text);
std::string hex_decode(const std::string& hex);

}  // namespace sakuradou

