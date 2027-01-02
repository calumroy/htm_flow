#pragma once
#include <htm_flow/htm_layer.hpp>
#include <htm_flow/layer_executor.hpp>
#include <taskflow/algorithm/for_each.hpp>
#include <algorithm>
#include <vector>

namespace trial {
using Bits = std::vector<int>;
struct Synapse {
  int source;
  float permanence;
};

// Sparse, bounded receptive fields. Use existing layer rates and capacity.
// Count support before learning. A new connection cannot justify itself.
struct Field {
  std::vector<Synapse> synapses;

  int matches(const Bits& active, float threshold) const {
    int count = 0;
    for (auto s : synapses) count += active[s.source] && s.permanence > threshold;
    return count;
  }

  void learn(const Bits& active, const Bits& ids, int capacity, float inc, float dec) {
    for (auto& s : synapses)
      s.permanence = std::clamp(s.permanence + (active[s.source] ? inc : -dec), 0.f, 1.f);
    synapses.erase(std::remove_if(synapses.begin(), synapses.end(),
                                  [](auto s) { return s.permanence == 0; }), synapses.end());
    for (int source : ids) {
      if (int(synapses.size()) >= capacity) break;
      if (std::none_of(synapses.begin(), synapses.end(),
                       [source](auto s) { return s.source == source; }))
        synapses.push_back({source, inc});
    }
  }
};

inline Bits indices(const Bits& mask) {
  Bits ids;
  for (int i = 0; i < int(mask.size()); ++i) if (mask[i]) ids.push_back(i);
  return ids;
}

// A correctly predicted cell remains eligible only during uninterrupted,
// non-bursting activity. No labels, sequence boundaries or lookahead.
inline void confirm(const htm_flow::HTMLayer& layer, const Bits& active, Bits& eligible) {
  const int width = layer.config().cells_per_column;
  const auto& bursts = layer.burst_columns_time();
  const auto& pred = layer.predict_cells_time();
  const int t = layer.timestep();
  for (int i = 0; i < int(active.size()); ++i) {
    const int b = 2 * (i / width);
    eligible[i] = active[i] && bursts[b] != t && bursts[b+1] != t &&
                  (eligible[i] || pred[2*i] == t-1 || pred[2*i+1] == t-1);
  }
}

struct Pool {
  std::vector<Field> fields;
  explicit Pool(int cells) : fields(cells) {}

  Bits overlap(const htm_flow::HTMLayerConfig& cfg, const Bits& previous, const Bits& input, Bits* carry = nullptr) {
    const int width = cfg.cells_per_column;
    Bits scores(previous.size()/width);
    const Bits ids = indices(input);
    if (ids.empty()) return scores;
    tf::Taskflow jobs;
    jobs.for_each_index(0, int(scores.size()), 1, [&](int col) {
      for (int i = col*width; i < (col+1)*width; ++i) if (previous[i]) {
        auto& field = fields[i];
        const int support = field.matches(input, cfg.connected_perm);
        scores[col] = std::max(scores[col], support);
        if (carry && support >= cfg.min_overlap) (*carry)[i] = 1;
        field.learn(input, ids, cfg.max_synapses_per_segment * cfg.max_segments_per_cell,
                    cfg.temp_spatial_permanence_inc, cfg.spatial_permanence_dec);
      }
    });
    htm_flow::layer_executor().run(jobs).wait();
    return scores;
  }
};

// Each receiver cell can connect to active upper cells. A synapse records
// whether the receiver's local prediction succeeded in that upper context.
struct Bus {
  std::vector<Field> fields;
  Bits previous_sources, candidates;
  explicit Bus(int cells) : fields(cells) {}

  Bits read(const Bits& sources, float threshold, bool veto) const {
    Bits support(fields.size());
    tf::Taskflow jobs;
    jobs.for_each_index(0, int(fields.size()), 1, [&](int i) {
      for (auto s : fields[i].synapses) if (sources[s.source]) {
        if (s.permanence > threshold) ++support[i];
        if (veto && s.permanence < -threshold) --support[i];
      }
    });
    htm_flow::layer_executor().run(jobs).wait();
    return support;
  }

  // Observe the outcome of the previous prediction only after the receiver
  // has processed the input. Also track suppressed local candidates so a
  // connection can recover after it incorrectly discouraged a prediction.
  void observe(const htm_flow::HTMLayer& layer, const Bits& active, const Bits& sources) {
    const auto& cfg = layer.config();
    const auto& bursts = layer.burst_columns_time();
    const int capacity = cfg.max_segments_per_cell * cfg.max_synapses_per_segment;
    const int t = layer.timestep();
    if (!candidates.empty() && !previous_sources.empty()) {
      tf::Taskflow jobs;
      jobs.for_each_index(0, int(candidates.size()), 1, [&](int k) {
        const int i = candidates[k];
        const int b = 2 * (i / cfg.cells_per_column);
        const bool burst = bursts[b] == t || bursts[b+1] == t;
        auto& synapses = fields[i].synapses;
        for (int source : previous_sources) {
          auto it = std::find_if(synapses.begin(), synapses.end(),
                               [source](auto s) { return s.source == source; });
          if (it == synapses.end()) {
            if (burst || int(synapses.size()) >= capacity) continue;
            synapses.push_back({source, 0});
            it = synapses.end() - 1;
          }
          auto& weight = it->permanence;
          if (burst) {
            if (weight < 0) weight = std::min(0.f, weight + cfg.sequence_permanence_inc);
          } else {
            const float delta = active[i] ? cfg.sequence_permanence_inc : -cfg.sequence_permanence_dec;
            weight = std::clamp(weight + delta, -1.f, 1.f);
          }
        }
        synapses.erase(std::remove_if(synapses.begin(), synapses.end(),
                                     [](auto s) { return s.permanence == 0; }), synapses.end());
      });
      htm_flow::layer_executor().run(jobs).wait();
    }
    previous_sources = indices(sources);
    candidates.clear();
    const auto& stamps = layer.active_segments_time();
    for (int i = 0; i < int(fields.size()); ++i) {
      const auto first = stamps.begin() + i * cfg.max_segments_per_cell;
      const auto last = first + cfg.max_segments_per_cell;
      if (std::find(first, last, t) != last) candidates.push_back(i);
    }
  }
};
} // namespace trial
