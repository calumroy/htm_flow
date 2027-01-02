#pragma once
#include "layer_evidence.hpp"
#include <numeric>
#include <random>

namespace trial {

// Only a new win can confirm a transition. Check the exact predicted cell,
// since a correct prediction of the column alone can lose the history.
struct Confirmations {
  Bits cells, ids;
  int errors = 0;

  void update(const htm_flow::HTMLayer& layer, const Bits& current, const Bits& previous) {
    const int width = layer.config().cells_per_column;
    cells.assign(current.size(), 0);
    ids.clear();
    errors = 0;
    const auto& pred = layer.predict_cells_time();
    const auto& bursts = layer.burst_columns_time();
    const int t = layer.timestep();
    for (int col = 0; col < layer.num_columns(); ++col) {
      const int base = col * width;
      const bool entered = std::none_of(previous.begin()+base, previous.begin()+base+width,
                                        [](int bit) { return bit != 0; });
      const bool burst = bursts[2*col] == t || bursts[2*col+1] == t;
      for (int i = base; i < base+width; ++i) {
        if (pred[2*i] != t-1 && pred[2*i+1] != t-1) continue;
        if (!current[i]) ++errors;
        else if (entered && !burst) {
          cells[i] = 1;
          ids.push_back(i);
        }
      }
    }
  }
};

// Each anchor recognises several different groups of confirmed successors.
// This trial uses the full input patch of the diagnostic layers. Never use
// sequence positions, boundaries or expected outcomes to update a group.
class SuccessorGroups {
  struct Segment {
    Field field;
    int last;
  };
  std::vector<std::vector<Segment>> banks;
  Bits anchors, priority;
  int step = 0;

  int support(int id, const Confirmations& input, const htm_flow::HTMLayerConfig& cfg, bool update) {
    auto& bank = banks[id];
    Segment* best = nullptr;
    int most = cfg.activation_threshold;
    for (auto& segment : bank) {
      const int votes = segment.field.matches(input.cells, 0.f);
      if (votes > most) {
        most = votes;
        best = &segment;
      }
    }
    // Connections count only after repeated observations. New learning
    // never contributes to the decision at this step.
    if (!update) {
      if (!best) return 0;
      const int known = best->field.matches(input.cells, cfg.connected_perm);
      return known - input.errors > cfg.activation_threshold ? known : 0;
    }
    int connected = 0;
    if (best) {
      connected = best->field.matches(input.cells, cfg.connected_perm);
    } else if (int(bank.size()) < cfg.max_segments_per_cell) {
      bank.emplace_back();
      best = &bank.back();
    } else {
      best = &*std::min_element(bank.begin(), bank.end(),
                    [](const auto& a, const auto& b) { return a.last < b.last; });
      best->field.synapses.clear();
    }
    best->last = step;
    best->field.learn(input.cells, input.ids, cfg.max_synapses_per_segment,
                      cfg.temp_spatial_permanence_inc, cfg.spatial_permanence_dec);
    return connected - input.errors > cfg.activation_threshold ? connected : 0;
  }

 public:
  explicit SuccessorGroups(int cells, int seed) : banks(cells), priority(cells) {
    std::iota(priority.begin(), priority.end(), 0);
    std::shuffle(priority.begin(), priority.end(), std::mt19937(seed));
  }

  // Immediately after match these are retained cells, before new admissions.
  const Bits& members() const { return anchors; }

  // Score only the previous sparse pool. One job owns each cell's bank.
  Bits match(const Confirmations& input, const htm_flow::HTMLayerConfig& cfg, bool learn, bool update = true) {
    ++step;
    Bits votes(anchors.size());
    const int count = int(input.ids.size());
    if (count - input.errors > cfg.activation_threshold && !anchors.empty()) {
      tf::Taskflow tasks;
      tasks.for_each_index(0, int(anchors.size()), 1, [&](int k) {
        votes[k] = learn ? support(anchors[k], input, cfg, update) : count;
      });
      htm_flow::layer_executor().run(tasks).wait();
    }
    Bits scores(banks.size()/cfg.cells_per_column);
    Bits retained;
    for (std::size_t k = 0; k < anchors.size(); ++k) {
      if (votes[k] == 0) continue;
      retained.push_back(anchors[k]);
      int& score = scores[anchors[k]/cfg.cells_per_column];
      score = std::max(score, votes[k]);
    }
    anchors.swap(retained);
    return scores;
  }

  // Keep output sparse. Existing matches keep their place. Seed vacancies
  // from newly confirmed winners with a fixed independent tie order.
  Bits finish(const Confirmations& fresh, int capacity, const Bits* actual = nullptr) {
    if (actual) {
      anchors.erase(std::remove_if(anchors.begin(), anchors.end(),
                    [&](int i) { return !(*actual)[i]; }), anchors.end());
    }
    Bits output(banks.size());
    for (int i : anchors) output[i] = 1;
    Bits candidates = fresh.ids;
    std::sort(candidates.begin(), candidates.end(),
              [&](int a, int b) { return priority[a] < priority[b]; });
    for (int i : candidates) {
      if (int(anchors.size()) >= capacity) break;
      if (!output[i]) {
        anchors.push_back(i);
        output[i] = 1;
      }
    }
    return output;
  }
};
} // namespace trial
