#pragma once
#include "successor_groups.hpp"
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace trial {

inline htm_flow::HTMLayerConfig group_config(int winners) {
  htm_flow::HTMLayerConfig cfg;
  cfg.cells_per_column = 4;
  cfg.max_synapses_per_segment = cfg.desired_local_activity = winners;
  cfg.max_segments_per_cell = 6;
  cfg.activation_threshold = cfg.min_num_syn_threshold = winners / 2;
  cfg.temp_spatial_permanence_inc = .12f;
  return cfg;
}

// Reconstruct the two inputs to a passive group bank from the unfiltered
// masks. Only the scoring program reads pattern identity or position.
class Transition {
  Bits active, predicted, stable;
 public:
  Confirmations fresh;
  Bits failed, sources;
  int missed = 0;

  explicit Transition(int columns) : active(columns), predicted(columns) {}

  void advance(const Bits& now, const Bits& next, const Bits& bursts) {
    fresh.cells.assign(4 * now.size(), 0);
    fresh.ids.clear();
    failed.clear();
    sources.swap(stable);
    stable.clear();
    fresh.errors = missed = 0;
    for (int c = 0; c < int(now.size()); ++c) {
      const bool entered = !active[c] && now[c];
      if (entered && bursts[c]) ++missed;
      for (int j = 0; j < 4; ++j) {
        const int bit = 1 << j;
        if (!bursts[c] && (now[c] & bit)) stable.push_back(c*4+j);
        if (!(predicted[c] & bit)) continue;
        if (!(now[c] & bit)) {
          ++fresh.errors;
          failed.push_back(c*4+j);
        } else if (entered && !bursts[c]) {
          fresh.ids.push_back(c*4+j);
          fresh.cells[c*4+j] = 1;
        }
      }
    }
    active = now;
    predicted = next;
  }
};

// Forecast reliability after each sensory column, across its different cells.
// This can only withhold support. It cannot confirm a cell or make it win.
class Reliability {
  std::vector<float> balance;
  Bits previous;
 public:
  explicit Reliability(int columns) : balance(columns) {}

  bool advance(const Bits& active, const Transition& lower,
               const htm_flow::HTMLayerConfig& cfg) {
    const int net = int(lower.fresh.ids.size()) - lower.fresh.errors - lower.missed;
    float sum = 0;
    for (int c : previous) {
      sum += balance[c];
      balance[c] += cfg.temp_spatial_permanence_inc * (net - balance[c]);
    }
    const bool reliable = sum > cfg.activation_threshold * previous.size();
    previous.clear();
    for (int c = 0; c < int(active.size()); ++c)
      if (active[c]) previous.push_back(c);
    return reliable;
  }
};

// A successful prediction may still be a lucky guess. Each destination cell
// keeps its own history. Read before updating, including on rejected steps.
class CellEvidence {
  std::vector<float> score;
 public:
  explicit CellEvidence(int cells) : score(cells) {}

  Confirmations filter(const Transition& lower, float rate) {
    Confirmations result;
    result.cells = lower.fresh.cells;
    result.errors = lower.fresh.errors;
    for (int i : lower.fresh.ids) {
      if (score[i] > 0) result.ids.push_back(i);
      else result.cells[i] = 0;
      score[i] += rate * (1.f - score[i]);
    }
    for (int i : lower.failed) score[i] += rate * (-1.f - score[i]);
    return result;
  }
};

// Ask whether a destination is reliable given the preceding active cells.
// These are possible sources, not a record of which segment actually fired.
class ContextEvidence {
  struct Link {
    int source;
    float score;
    int last;
  };
  std::vector<std::vector<Link>> links;
  int step = 0;

 public:
  explicit ContextEvidence(int cells) : links(cells) {}

  Confirmations filter(const Transition& lower, const htm_flow::HTMLayerConfig& cfg) {
    ++step;
    const int capacity = cfg.max_segments_per_cell * cfg.max_synapses_per_segment;
    Bits targets = lower.fresh.ids;
    targets.insert(targets.end(), lower.failed.begin(), lower.failed.end());
    Confirmations result;
    result.cells = lower.fresh.cells;
    result.errors = lower.fresh.errors;
    // Unique, disjoint target lists. Each job owns its destination's links.
    tf::Taskflow tasks;
    tasks.for_each_index(0, int(targets.size()), 1, [&](int k) {
      const int id = targets[k];
      auto& bank = links[id];
      const float outcome = lower.fresh.cells[id] ? 1.f : -1.f;
      float votes = 0;
      Bits novel;
      for (int src : lower.sources) {
        auto it = std::find_if(bank.begin(), bank.end(),
                               [src](const Link& l) { return l.source == src; });
        if (it == bank.end()) {
          novel.push_back(src);
          continue;
        }
        votes += it->score;
        it->score += cfg.temp_spatial_permanence_inc * (outcome - it->score);
        it->last = step;
      }
      if (votes <= 0) result.cells[id] = 0;
      // Allocate only after reading every existing vote. Never replace a
      // participating link, even if a frame exceeds the available capacity.
      for (int src : novel) {
        Link link{src, cfg.temp_spatial_permanence_inc * outcome, step};
        if (int(bank.size()) < capacity) bank.push_back(link);
        else {
          auto oldest = std::min_element(bank.begin(), bank.end(),
                            [](const Link& a, const Link& b) { return a.last < b.last; });
          if (oldest->last == step) break;
          *oldest = link;
        }
      }
    });
    htm_flow::layer_executor().run(tasks).wait();
    for (int id : lower.fresh.ids)
      if (result.cells[id]) result.ids.push_back(id);
    return result;
  }
};

// One balance per segment. Every forecasting segment observes the outcome,
// but a destination can contribute at most one confirmation to the pool.
class SegmentEvidence {
  std::vector<float> scores;
  std::vector<Bits> causes;
  Bits touched, edited;
  int slots;
 public:
  SegmentEvidence(int cells, int capacity)
      : scores(cells*capacity), causes(cells), slots(capacity) {}

  void record(const Bits& fired, const Bits& growth) {
    for (int i : fired) {
      auto& cell = causes.at(i / slots);
      if (i < 0 || std::find(cell.begin(), cell.end(), i) != cell.end())
        throw std::runtime_error("Invalid forecasting segment");
      if (cell.empty()) touched.push_back(i / slots);
      cell.push_back(i);
    }
    edited = growth;
  }

  Confirmations filter(const Transition& lower, float rate) {
    Confirmations result;
    result.errors = lower.fresh.errors;
    result.cells = lower.fresh.cells;
    auto update = [&](int cell, float outcome) {
      if (causes[cell].empty()) throw std::runtime_error("Missing forecast evidence");
      bool trusted = false;
      for (int slot : causes[cell]) {
        trusted |= scores[slot] > 0;
        scores[slot] += rate * (outcome - scores[slot]);
      }
      return trusted;
    };
    for (int cell : lower.fresh.ids) {
      if (update(cell, 1.f)) result.ids.push_back(cell);
      else result.cells[cell] = 0;
    }
    for (int cell : lower.failed) update(cell, -1.f);
    // Growth follows prediction. Resolve the old prediction first, then
    // retire the slot even when the update only proposed partial growth.
    for (int slot : edited) scores.at(slot) = 0;
    for (int cell : touched) causes[cell].clear();
    touched.clear();
    edited.clear();
    return result;
  }
};

// Each bank sees the same evidence at the same instant. The controls
// distinguish rejecting a continuation from refusing to learn it.
inline int replay(int columns, int winners, int seed, bool segments = false) {
  if (winners < 2 || columns < winners) throw std::invalid_argument("Invalid dimensions");
  const auto cfg = group_config(winners);
  Transition lower(columns), upper(columns);
  SuccessorGroups original(columns*4, seed+1), misses = original, agreement = original,
                  credit = original, history = original, selective = original, contextual = original;
  SegmentEvidence evidence(columns*4, cfg.max_segments_per_cell);
  ContextEvidence context(columns*4);
  CellEvidence cells(columns*4);
  Reliability reliability(columns);
  bool trusted = false;
  Bits active(columns), next(columns), bursts(columns);
  std::string line;
  bool pending = false;
  while (std::getline(std::cin, line)) {
    std::istringstream row(line);
    // Only layer ID and activity fields are accepted.
    int layer;
    if (!(row >> layer) || layer != (pending ? 2 : 1))
      throw std::runtime_error("Expected lower then upper frame");
    std::fill(active.begin(), active.end(), 0);
    std::fill(next.begin(), next.end(), 0);
    std::fill(bursts.begin(), bursts.end(), 0);
    int c, mask, pred, burst;
    char a, b, d;
    while (row >> std::ws && !row.eof()) {
      if (!(row >> c >> a >> mask >> b >> pred >> d >> burst) ||
          a != ',' || b != ',' || d != ',' || c < 0 || c >= columns ||
          mask < 0 || mask > 15 || pred < 0 || pred > 15 ||
          (burst != 0 && burst != 1) || (burst && !mask) || (!mask && !pred) || active[c] || next[c])
        throw std::runtime_error("Invalid cell masks");
      active[c] = mask;
      next[c] = pred;
      bursts[c] = burst;
    }
    pending = layer == 1;
    if (pending) {
      lower.advance(active, next, bursts);
      trusted = reliability.advance(active, lower, cfg);
      continue;
    }
    upper.advance(active, next, bursts);
    const bool supported = int(upper.fresh.ids.size()) - upper.fresh.errors >
                           cfg.activation_threshold;
    auto emit = [&](SuccessorGroups& bank, const Confirmations& evidence, bool update) {
      bank.match(evidence, cfg, true, update);
      std::cout << ' ' << bank.members().size();
      bank.finish(upper.fresh, winners);
      for (int id : bank.members()) std::cout << ',' << id;
    };
    std::cout << lower.fresh.ids.size() << ' ' << lower.fresh.errors << ' ' << lower.missed
              << ' ' << upper.fresh.ids.size() << ' ' << upper.fresh.errors << ' ' << upper.missed;
    emit(original, lower.fresh, true);
    if (segments) {
      emit(selective, cells.filter(lower, cfg.temp_spatial_permanence_inc), true);
      emit(contextual, evidence.filter(lower, cfg.temp_spatial_permanence_inc), true);
      // Read the current forecast only after resolving the previous one.
      if (!std::getline(std::cin, line)) throw std::runtime_error("Missing segment trace");
      std::istringstream ids(line);
      Bits fired, growth;
      int id;
      while (ids >> id) {
        if (id >= 0) fired.push_back(id);
        else growth.push_back(-(id+1));
      }
      if (!ids.eof()) throw std::runtime_error("Invalid segment trace");
      evidence.record(fired, growth);
      std::cout << '\n';
      continue;
    }
    auto stricter = lower.fresh;
    stricter.errors += lower.missed;
    emit(misses, stricter, true);
    emit(agreement, supported ? lower.fresh : Confirmations{}, true);
    emit(credit, lower.fresh, supported);
    emit(history, trusted ? lower.fresh : Confirmations{}, true);
    emit(selective, cells.filter(lower, cfg.temp_spatial_permanence_inc), true);
    emit(contextual, context.filter(lower, cfg), true);
    std::cout << '\n';
  }
  if (pending) throw std::runtime_error("Missing upper frame");
  return 0;
}
} // namespace trial
