#pragma once

// PoolForecaster is a test tool, not part of the HTM learning algorithm.
// It checks whether the active distal segments in one layer distinguish
// what happens next, even when the layer's own prediction is wrong.
//
// Choose how many steps to look ahead and call observe() after each training
// step. For example, with a horizon of three, a sequence segment that fires
// at step 10 gets a result after step 13. The tool records which target
// layer columns were active at least twice in steps 11–13 (the pool) and
// which were active at step 13 (the endpoint). Each segment keeps only its
// latest completed result.
//
// Stop calling observe() to test what the tool learned. In predict(), each
// active sequence segment with a stored result votes for its saved columns.
// A column needs more than half the votes to appear in either set.
//
// The tool never changes the HTM. Its own memory can give a correct answer
// even with temporal pooling off. Score the layer's predictive cells separately.

#include <algorithm>
#include <deque>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <htm_flow/htm_layer.hpp>

namespace htm_flow::diagnostics {

class PoolForecaster {
public:
  struct Forecast {
    std::vector<int> pool;
    std::vector<int> endpoint;
  };

  // Both layers must outlive the forecaster. They can be the same layer.
  PoolForecaster(const htm_flow::HTMLayer& context, const htm_flow::HTMLayer& target, int horizon)
      : context_(context), target_(target), horizon_(horizon), counts_(target.num_columns()) {
    if (horizon < 2) throw std::invalid_argument("A pool needs at least two steps");
  }

  // Call after each training step. A gap discards incomplete windows.
  void observe() {
    const int now = context_.timestep();
    if (now != target_.timestep()) throw std::logic_error("Forecast layers must step together");
    if (now <= last_step_) throw std::logic_error("Expected a new layer step");
    if (now != last_step_ + 1) {
      pending_.clear();
      std::fill(counts_.begin(), counts_.end(), 0);
    }
    last_step_ = now;
    const auto& winners = target_.active_column_indices();
    for (int col : winners) ++counts_[col];
    if (pending_.size() == horizon_) {
      // Exclude the cue itself. At t, the outcome for t-h is now complete.
      const auto& cue = pending_.front();
      for (int col : cue.winners) --counts_[col];
      if (!cue.segments.empty()) {
        auto outcome = std::make_shared<Forecast>();
        outcome->endpoint = winners;
        for (int col = 0; col < target_.num_columns(); ++col) {
          if (counts_[col] >= 2) outcome->pool.push_back(col);
        }
        for (const auto& [slot, stamp] : cue.segments) {
          learned_[slot] = {stamp, outcome};
        }
      }
      pending_.pop_front();
    }
    pending_.push_back({winners, active_segments()});
  }

  // Read only completed outcomes. A tied vote predicts nothing for that
  // column. Stop calling observe() to freeze the associations for evaluation.
  Forecast predict() const {
    std::vector<int> pooled(counts_.size()), endpoint(counts_.size());
    int votes = 0;
    for (const auto& [slot, stamp] : active_segments()) {
      const auto it = learned_.find(slot);
      // A recycled segment must not inherit its previous context's forecast.
      if (it == learned_.end() || it->second.stamp != stamp) continue;
      ++votes;
      for (int col : it->second.outcome->pool) ++pooled[col];
      for (int col : it->second.outcome->endpoint) ++endpoint[col];
    }
    Forecast result;
    for (int col = 0; col < target_.num_columns(); ++col) {
      if (pooled[col] > votes / 2) result.pool.push_back(col);
      if (endpoint[col] > votes / 2) result.endpoint.push_back(col);
    }
    return result;
  }

private:
  struct Segment {
    int slot;
    int stamp;
  };
  struct Observation {
    std::vector<int> winners;
    std::vector<Segment> segments;
  };
  struct Association {
    int stamp;
    std::shared_ptr<const Forecast> outcome;
  };

  std::vector<Segment> active_segments() const {
    const auto& fired = context_.active_segments_time();
    const auto& sequence = context_.sequence_segments_time();
    std::vector<Segment> result;
    for (int i = 0; i < static_cast<int>(fired.size()); ++i) {
      if (fired[i] == context_.timestep() && sequence[i] >= 0) result.push_back({i, sequence[i]});
    }
    return result;
  }

  const htm_flow::HTMLayer& context_;
  const htm_flow::HTMLayer& target_;
  const std::size_t horizon_;
  int last_step_ = 0;
  std::vector<int> counts_;
  std::deque<Observation> pending_;
  std::unordered_map<int, Association> learned_;
};

}  // namespace htm_flow::diagnostics
