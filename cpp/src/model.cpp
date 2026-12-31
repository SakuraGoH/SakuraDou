#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include <torch/torch.h>

namespace sakuradou {
namespace {

PolicyEvaluation evaluate_module(torch::jit::Module& module,
                                 const std::vector<float>& rank,
                                 const std::vector<float>& global,
                                 int rank_dim, int global_dim, int q_dim,
                                 const std::string& label) {
  if (static_cast<int>(rank.size()) != kRanks * rank_dim ||
      static_cast<int>(global.size()) != global_dim) {
    throw std::runtime_error(label + " input has an unexpected feature size");
  }
  try {
    torch::NoGradGuard no_grad;
    auto rank_tensor = torch::from_blob(
        const_cast<float*>(rank.data()), {1, kRanks, rank_dim},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    auto global_tensor = torch::from_blob(
        const_cast<float*>(global.data()), {1, global_dim},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    std::vector<torch::jit::IValue> inputs;
    inputs.emplace_back(rank_tensor);
    inputs.emplace_back(global_tensor);
    auto output = module.forward(inputs);
    auto tuple = output.toTuple();
    if (!tuple || tuple->elements().size() != 3) {
      throw std::runtime_error(label + " did not return (q, value, win_logit)");
    }
    auto q = tuple->elements()[0].toTensor().to(torch::kCPU).contiguous();
    if (q.dim() != 2 || q.size(0) != 1 || q.size(1) != q_dim) {
      throw std::runtime_error(label + " returned an unexpected Q shape");
    }
    auto logits = tuple->elements()[2].toTensor().to(torch::kCPU).contiguous();
    if (logits.numel() != 1) {
      throw std::runtime_error(label + " returned an unexpected win-probability shape");
    }
    PolicyEvaluation evaluation;
    evaluation.q.resize(static_cast<size_t>(q_dim));
    std::memcpy(evaluation.q.data(), q.data_ptr<float>(),
                static_cast<size_t>(q_dim) * sizeof(float));
    float logit = logits.data_ptr<float>()[0];
    evaluation.win_probability = 1.0f / (1.0f + std::exp(-logit));
    return evaluation;
  } catch (const std::exception& error) {
    throw std::runtime_error("TorchScript inference failed for " + label + ": " +
                             error.what());
  }
}

}  // namespace

PolicyBundle::PolicyBundle(const std::string& bundle_dir, int action_count,
                           int threads)
    : action_count_(action_count) {
  if (action_count_ <= 0) throw std::runtime_error("action_count must be positive");
  at::set_num_threads(std::max(1, threads));
  namespace fs = std::filesystem;
  for (int position = 0; position < 3; ++position) {
    fs::path path = fs::path(bundle_dir) /
                    ("actor_" + std::to_string(position) + ".pt");
    if (!fs::exists(path)) {
      throw std::runtime_error("missing TorchScript actor: " + path.string());
    }
    try {
      actors_.push_back(torch::jit::load(path.string(), torch::kCPU));
      actors_.back().eval();
    } catch (const std::exception& error) {
      throw std::runtime_error("failed to load TorchScript actor " + path.string() +
                               ": " + error.what());
    }
  }
  fs::path bid_path = fs::path(bundle_dir) / "bid_actor.pt";
  if (!fs::exists(bid_path)) {
    throw std::runtime_error("missing TorchScript bid actor: " + bid_path.string());
  }
  try {
    bid_actor_ = torch::jit::load(bid_path.string(), torch::kCPU);
    bid_actor_.eval();
  } catch (const std::exception& error) {
    throw std::runtime_error("failed to load TorchScript bid actor " +
                             bid_path.string() + ": " + error.what());
  }
}

std::vector<float> PolicyBundle::q_values(int position,
                                          const std::vector<float>& rank,
                                          const std::vector<float>& global) {
  return evaluate_play(position, rank, global).q;
}

PolicyEvaluation PolicyBundle::evaluate_play(int position,
                                             const std::vector<float>& rank,
                                             const std::vector<float>& global) {
  if (position < 0 || position >= 3) {
    throw std::runtime_error("invalid policy position");
  }
  return evaluate_module(actors_[position], rank, global, kRankFeatures,
                         kGlobalFeatures, action_count_,
                         "play actor " + std::to_string(position));
}

std::vector<float> PolicyBundle::bid_q_values(const std::vector<float>& rank,
                                              const std::vector<float>& global) {
  return evaluate_bid(rank, global).q;
}

PolicyEvaluation PolicyBundle::evaluate_bid(const std::vector<float>& rank,
                                            const std::vector<float>& global) {
  return evaluate_module(bid_actor_, rank, global, kBidRankFeatures,
                         kBidGlobalFeatures, kBidActionCount, "bid actor");
}

}  // namespace sakuradou
