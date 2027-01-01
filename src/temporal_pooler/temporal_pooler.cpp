#include <htm_flow/temporal_pooler/temporal_pooler.hpp>
#include <htm_flow/sequence_pooler/distinct_targets.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <taskflow/algorithm/for_each.hpp>

namespace temporal_pooler {

using sequence_pooler::DistalSynapse;
using sequence_pooler::idx_distal_synapse;

TemporalPoolerCalculator::TemporalPoolerCalculator(const Config& cfg) : cfg_(cfg) {
  assert(cfg_.num_columns > 0);
  assert(cfg_.cells_per_column > 0);
  assert(cfg_.max_segments_per_cell > 0);
  assert(cfg_.max_synapses_per_segment > 0);
  assert(cfg_.num_pot_synapses > 0);

  const int num_cells = cfg_.num_columns * cfg_.cells_per_column;
  last_distal_update_time_.assign(
      num_cells * cfg_.max_segments_per_cell, -1);
  if (cfg_.unique_sequence_targets) successors_.resize(num_cells);
  last_new_predicted_win_.assign(cfg_.num_columns, -1);
  last_active_predict_support_by_column_.assign(cfg_.num_columns, 0);

  new_learn_cells_time_.assign(num_cells * 2, -1);
}

int TemporalPoolerCalculator::last_distal_update_time(
    int col, int cell, int segment) const {
  if (col < 0 || col >= cfg_.num_columns ||
      cell < 0 || cell >= cfg_.cells_per_column ||
      segment < 0 || segment >= cfg_.max_segments_per_cell) {
    return -1;
  }
  return last_distal_update_time_[
      static_cast<std::size_t>(idx_cell_seg(col, cell, segment))];
}


// Each column learns from its own confirmed wins. The legacy mode
// keeps its earlier prediction-based credit for compatibility.
TemporalPoolerCalculator::ProximalUpdateStats TemporalPoolerCalculator::update_proximal(
    int support_time,
    const std::vector<int>& col_pot_inputs01,
    std::vector<float>& col_syn_perm,
    const std::vector<uint8_t>* col_active01,
    const std::vector<int>* predict_cells_time, float connected_perm) {
  const float threshold = connected_perm < 0 ? cfg_.connect_permanence : connected_perm;
  ProximalUpdateStats stats;
  if (support_time != last_active_predict_support_time_ ||
      cfg_.spatial_permanence_inc <= 0.0f) {
    return stats;
  }

  assert(static_cast<int>(col_pot_inputs01.size()) == cfg_.num_columns * cfg_.num_pot_synapses);
  assert(static_cast<int>(col_syn_perm.size()) == cfg_.num_columns * cfg_.num_pot_synapses);

  // The extra state is optional so older/unit callers can still exercise the
  // active-predict path. Without it, we cannot tell which columns lost
  // inhibition or which were predicted at support_time - 1.
  const bool can_check_prev_predict =
      col_active01 != nullptr && predict_cells_time != nullptr;
  if (can_check_prev_predict) {
    assert(static_cast<int>(col_active01->size()) == cfg_.num_columns);
    assert(static_cast<int>(predict_cells_time->size()) == cfg_.num_columns * cfg_.cells_per_column * 2);
  }

  // Convert distal confidence into real proximal permanence so columns that TP
  // predicted can eventually win spatial overlap instead of only predicting.
  const int n = std::min(cfg_.num_columns,
                         static_cast<int>(last_active_predict_support_by_column_.size()));
  std::vector<ProximalUpdateStats> per_column_stats(static_cast<std::size_t>(n));
  tf::Taskflow taskflow;
  taskflow.for_each_index(0, n, 1, [&](int col) {
    const int support = last_active_predict_support_by_column_[static_cast<std::size_t>(col)];
    const bool active_now = can_check_prev_predict &&
                            ((*col_active01)[static_cast<std::size_t>(col)] == 1);

    // A new, correctly predicted winner leaves a one-step eligibility
    // trace. Learn its successor locally, even before the column can
    // win both inputs. Never extend the trace through continued wins.
    const bool entrant = support_time > 1 && last_new_predicted_win_[col] == support_time - 1;
    float total_strength = support > 0 ? cfg_.active_predict_proximal_scale : 0.0f;
    std::vector<int> recurring;
    if (can_check_prev_predict && !active_now) {
      if (cfg_.unique_sequence_targets) {
        if (!entrant || cfg_.prev_predict_proximal_scale <= 0) return;
        const auto base = static_cast<std::size_t>(col) * cfg_.num_pot_synapses;
        // A prediction confirmed at t-1 supplies one observation of its
        // successor at t. Compare only with that same cell's last sample.
        for (int cell = 0; cell < cfg_.cells_per_column; ++cell) {
          auto& trace = successors_[idx_cell_flat(col, cell)];
          if (trace.entry != support_time - 1) continue;
          trace.entry = -1;
          for (int syn : trace.inputs)
            if (col_pot_inputs01[base + syn]) recurring.push_back(syn);
          trace.inputs.clear();
          for (int syn = 0; syn < cfg_.num_pot_synapses; ++syn)
            if (col_pot_inputs01[base + syn]) trace.inputs.push_back(syn);
        }
        if (recurring.empty()) return;
        // A proximal synapse belongs to the column. Give credit once even
        // when more than one cell supplied the same evidence.
        std::sort(recurring.begin(), recurring.end());
        recurring.erase(std::unique(recurring.begin(), recurring.end()), recurring.end());
        total_strength += cfg_.prev_predict_proximal_scale;
      } else if (column_has_temporal_support(*predict_cells_time, col, support_time - 1)) {
        total_strength += cfg_.prev_predict_proximal_scale * (entrant ? 1.0f : 0.5f);
      }
    }
    if (total_strength <= 0.0f) {
      return;
    }
    const float inc = cfg_.spatial_permanence_inc * total_strength;
    const std::size_t base =
        static_cast<std::size_t>(col) * static_cast<std::size_t>(cfg_.num_pot_synapses);
    auto& local = per_column_stats[static_cast<std::size_t>(col)];
    local.reinforced_columns = 1;

    const auto reinforce = [&](int syn) {
      const auto idx = base + syn;
      ++local.reinforced_inputs;
      const bool was_connected = col_syn_perm[idx] > threshold;
      const float p = col_syn_perm[idx] + inc;
      const float after = (p > 1.0f) ? 1.0f : p;
      if (!was_connected && after > threshold) {
        ++local.newly_connected;
      }
      local.permanence_delta += after - col_syn_perm[idx];
      col_syn_perm[idx] = after;
    };
    if (!recurring.empty()) {
      for (int syn : recurring) reinforce(syn);
    } else {
      for (int syn = 0; syn < cfg_.num_pot_synapses; ++syn)
        if (col_pot_inputs01[base + syn] == 1) reinforce(syn);
    }
  }).name("temporal_pooler_update_proximal_for_each_column");

  executor_.run(taskflow).wait();

  for (const auto& local : per_column_stats) {
    stats.reinforced_columns += local.reinforced_columns;
    stats.reinforced_inputs += local.reinforced_inputs;
    stats.newly_connected += local.newly_connected;
    stats.permanence_delta += local.permanence_delta;
  }
  return stats;
}

std::uint64_t TemporalPoolerCalculator::splitmix64(std::uint64_t x) {
  // http://xorshift.di.unimi.it/splitmix64.c
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

std::size_t TemporalPoolerCalculator::deterministic_pick(std::uint64_t seed, std::size_t mod) {
  // We need deterministic "random-like" sampling that is:
  // - reproducible across runs
  // - thread-safe (no shared RNG state inside taskflow loops)
  // - cheap
  //
  // This replaces python's `random.sample(list, 1)` usage for synapse endpoints.
  if (mod == 0) {
    return 0;
  }
  return static_cast<std::size_t>(splitmix64(seed) % static_cast<std::uint64_t>(mod));
}

bool TemporalPoolerCalculator::check_cell_time(const std::vector<int>& cells_time,
                                               int col,
                                               int cell,
                                               int time_step) const {
  // Check if the given cell was in a particular state at `time_step`,
  // where the state-history tensor stores the last two timesteps for that state.
  const int t0 = cells_time[static_cast<std::size_t>(idx_cell_time(col, cell, 0))];
  const int t1 = cells_time[static_cast<std::size_t>(idx_cell_time(col, cell, 1))];
  return (t0 == time_step) || (t1 == time_step);
}

bool TemporalPoolerCalculator::check_column_time(const std::vector<int>& columns_time,
                                                 int col,
                                                 int time_step) const {
  const int t0 = columns_time[static_cast<std::size_t>(col * 2)];
  const int t1 = columns_time[static_cast<std::size_t>(col * 2 + 1)];
  return (t0 == time_step) || (t1 == time_step);
}

bool TemporalPoolerCalculator::column_has_temporal_support(const std::vector<int>& predict_cells_time,
                                                           int col,
                                                           int time_step) const {
  // A cell is only marked predictive by PredictCellsCalculator after one of
  // its segments was stamped active at the same timestep, so a predictive
  // cell at `time_step` is segment-backed by construction. Do not re-check
  // `active_segs_time` here: it holds one stamp per segment, and a segment
  // that fired again at a later step has overwritten the earlier stamp.
  for (int cell = 0; cell < cfg_.cells_per_column; ++cell) {
    if (check_cell_predict(predict_cells_time, col, cell, time_step)) {
      return true;
    }
  }
  return false;
}

bool TemporalPoolerCalculator::check_cell_predict(const std::vector<int>& predict_cells_time,
                                                  int col,
                                                  int cell,
                                                  int time_step) const {
  // Check if the given cell was predicting at the timestep given.
  // Mirrors python `checkCellPredict`.
  const int p0 = predict_cells_time[static_cast<std::size_t>(idx_cell_time(col, cell, 0))];
  const int p1 = predict_cells_time[static_cast<std::size_t>(idx_cell_time(col, cell, 1))];
  return (p0 == time_step) || (p1 == time_step);
}

bool TemporalPoolerCalculator::check_cell_active_predict(const std::vector<int>& active_cells_time,
                                                        const std::vector<int>& predict_cells_time,
                                                        const std::vector<int>& burst_cols_time,
                                                        int col,
                                                        int cell,
                                                        int time_step) const {
  // Activity created by a current burst is not a correct prediction and must
  // not authorize temporal-pooling learning. This matters for a column that
  // was bursting at t-1 and keeps winning: all its cells stay active, and any
  // of them may have become predictive at t-1 from the burst activity.
  if (check_column_time(burst_cols_time, col, time_step)) {
    return false;
  }

  // Predictive at t-1 implies a segment was active at t-1 (see
  // column_has_temporal_support), so no separate segment check is made.
  const bool cell_active = check_cell_time(active_cells_time, col, cell, time_step);
  const bool was_predict = check_cell_predict(predict_cells_time, col, cell, time_step - 1);
  return cell_active && was_predict;
}

void TemporalPoolerCalculator::update_new_learn_cells_time(
    int time_step,
    const std::vector<std::pair<int, int>>& new_learn_cells_list,
    const std::vector<int>& learn_cells_time) {
  // Update `new_learn_cells_time_` for cells that *just entered* learning state.
  //
  // Why track "entry" times separately?
  // The distal temporal pooler wants a set of cells that *most recently entered* learning
  // state (not cells that have merely stayed learning for many timesteps). This is used
  // to choose endpoints for new synapses (a proxy for "recently relevant context").
  //
  // Mirrors python logic in `getPrev2NewLearnCells` where `newLearnCellsTime` stores entry times.
  for (const auto& cc : new_learn_cells_list) {
    const int col = cc.first;
    const int cell = cc.second;
    // Only update if the cell was NOT learning at (time_step-1).
    if (!check_cell_time(learn_cells_time, col, cell, time_step - 1)) {
      const int i0 = idx_cell_time(col, cell, 0);
      const int i1 = idx_cell_time(col, cell, 1);
      if (new_learn_cells_time_[static_cast<std::size_t>(i0)] <= new_learn_cells_time_[static_cast<std::size_t>(i1)]) {
        new_learn_cells_time_[static_cast<std::size_t>(i0)] = time_step;
      } else {
        new_learn_cells_time_[static_cast<std::size_t>(i1)] = time_step;
      }
      learn_entry_log_.push_back({time_step, col, cell});
    }
  }
}

std::vector<std::pair<int, int>> TemporalPoolerCalculator::get_prev2_new_learn_cells(
    int time_step,
    const std::vector<int>& active_cells_time,
    int num_cells_needed) const {
  // Find cells that most recently entered learning state, but were NOT active at (time_step-1).
  //
  // This mirrors the intent of python `getPrev2NewLearnCells`:
  // - scan from most recent learning-entry events backwards
  // - collect at least `num_cells_needed` cells (if available)
  // - once you hit exactly `num_cells_needed` at some `latest_time_step`, also include any other
  //   cells that entered learning at that same timestep, then stop.
  //
  // Sequence memory already learns the transition from t-1. This scan
  // includes entries at t and may reach back through several earlier steps.
  std::vector<std::pair<int, int>> out;
  out.reserve(static_cast<std::size_t>(num_cells_needed));

  std::unordered_set<int> seen;
  seen.reserve(static_cast<std::size_t>(num_cells_needed) * 2u);

  bool found_num_cells = false;
  int latest_time_step = -1;

  for (std::size_t r = learn_entry_log_.size(); r-- > 0;) {
    const auto [t, col, cell] = learn_entry_log_[r];

    if (t < 0) {
      continue;
    }
    if (found_num_cells && t < latest_time_step) {
      break;
    }
    if (found_num_cells && t != latest_time_step) {
      continue;
    }

    // Must not have been active at (time_step-1).
    if (check_cell_time(active_cells_time, col, cell, time_step - 1)) {
      continue;
    }

    const int key = idx_cell_flat(col, cell);
    if (!seen.insert(key).second) {
      continue;
    }

    out.push_back({col, cell});
    if (static_cast<int>(out.size()) == num_cells_needed) {
      found_num_cells = true;
      latest_time_step = t;
    }
  }
  return out;
}

int TemporalPoolerCalculator::segment_num_synapses_active_prev2(
    const std::vector<DistalSynapse>& distal_synapses,
    const std::unordered_set<int>& prev2_set,
    int origin_col,
    int origin_cell,
    int seg) const {
  // Matching includes positive permanence below the connection threshold.
  // Mirrors python `segmentNumSynapsesActive`.
  int count = 0;
  for (int syn = 0; syn < cfg_.max_synapses_per_segment; ++syn) {
    const std::size_t idx = idx_distal_synapse(static_cast<std::size_t>(origin_col),
                                               static_cast<std::size_t>(origin_cell),
                                               static_cast<std::size_t>(seg),
                                               static_cast<std::size_t>(syn),
                                               static_cast<std::size_t>(cfg_.cells_per_column),
                                               static_cast<std::size_t>(cfg_.max_segments_per_cell),
                                               static_cast<std::size_t>(cfg_.max_synapses_per_segment));
    const DistalSynapse& s = distal_synapses[idx];
    // Match sub-connected synapses as well so freshly-created temporal-pooling
    // segments can be found and reinforced before they cross connect_permanence.
    if (s.perm > 0.0f) {
      const int key = idx_cell_flat(s.target_col, s.target_cell);
      if (prev2_set.find(key) != prev2_set.end()) {
        ++count;
      }
    }
  }
  return count;
}

std::pair<int, bool> TemporalPoolerCalculator::select_pooling_segment(
    const std::vector<DistalSynapse>& distal_synapses,
    const std::unordered_set<int>& prev2_set,
    const std::vector<int>& active_segs_time,
    const std::vector<int>& learn_segs_time,
    int origin_col, int origin_cell) const {
  const int base = idx_cell_seg(origin_col, origin_cell, 0);
  int oldest = -1;
  int last_empty = -1;
  int best_seg = -1;
  int best_cnt = cfg_.min_num_syn_threshold;
  for (int seg = 0; seg < cfg_.max_segments_per_cell; ++seg) {
    // A sequence segment can be learning a transition before it first fires.
    // Its last activation alone cannot tell us whether the slot is free.
    if (!learn_segs_time.empty() && learn_segs_time[base + seg] >= 0) continue;
    if (oldest < 0 || active_segs_time[base + seg] < active_segs_time[base + oldest]) {
      oldest = seg;
    }
    if (cfg_.unique_sequence_targets && last_empty < 0 && active_segs_time[base + seg] < 0) {
      const auto first = distal_synapses.begin() +
          static_cast<std::size_t>(base + seg) * cfg_.max_synapses_per_segment;
      if (std::none_of(first, first + cfg_.max_synapses_per_segment,
                       [](const DistalSynapse& s) { return s.perm > 0.0f; })) {
        last_empty = seg;
      }
    }
    const int cnt = segment_num_synapses_active_prev2(distal_synapses, prev2_set, origin_col, origin_cell, seg);
    if (cnt > best_cnt) {
      best_cnt = cnt;
      best_seg = seg;
    }
  }
  if (best_seg >= 0) return {best_seg, true};
  return {last_empty >= 0 ? last_empty : oldest, false};
}

void TemporalPoolerCalculator::get_segment_active_synapses(const std::vector<DistalSynapse>& distal_synapses,
                                                          const std::vector<int>& active_cells_time,
                                                          int time_step,
                                                          int origin_col,
                                                          int origin_cell,
                                                          int seg,
                                                          int8_t* out01) const {
  // Build a 0/1 list of which synapses in the segment are active at `time_step`.
  // A synapse is active if its endpoint cell is active at that timestep.
  // Mirrors python `getSegmentActiveSynapses`.
  //
  // Note: the python routine does NOT require permanence>connect_permanence here; it checks
  // activity of endpoints regardless (we mirror that behavior).
  for (int syn = 0; syn < cfg_.max_synapses_per_segment; ++syn) {
    const std::size_t idx = idx_distal_synapse(static_cast<std::size_t>(origin_col),
                                               static_cast<std::size_t>(origin_cell),
                                               static_cast<std::size_t>(seg),
                                               static_cast<std::size_t>(syn),
                                               static_cast<std::size_t>(cfg_.cells_per_column),
                                               static_cast<std::size_t>(cfg_.max_segments_per_cell),
                                               static_cast<std::size_t>(cfg_.max_synapses_per_segment));
    const DistalSynapse& s = distal_synapses[idx];
    out01[syn] = check_cell_time(active_cells_time, s.target_col, s.target_cell, time_step) ? 1 : 0;
  }
}

void TemporalPoolerCalculator::update_distal_synapses(int origin_col,
                                                     int origin_cell,
                                                     int seg,
                                                     const int8_t* seg_active_syn01,
                                                     std::vector<DistalSynapse>& distal_synapses) const {
  for (int syn = 0; syn < cfg_.max_synapses_per_segment; ++syn) {
    if (seg_active_syn01[syn] != 1) {
      continue;
    }
    const std::size_t idx = idx_distal_synapse(static_cast<std::size_t>(origin_col),
                                               static_cast<std::size_t>(origin_cell),
                                               static_cast<std::size_t>(seg),
                                               static_cast<std::size_t>(syn),
                                               static_cast<std::size_t>(cfg_.cells_per_column),
                                               static_cast<std::size_t>(cfg_.max_segments_per_cell),
                                               static_cast<std::size_t>(cfg_.max_synapses_per_segment));
    float p = distal_synapses[idx].perm + cfg_.seq_permanence_inc;
    distal_synapses[idx].perm = (p > 1.0f) ? 1.0f : p;
  }
}

void TemporalPoolerCalculator::overwrite_segment_with_prev2(
    int time_step,
    int origin_col,
    int origin_cell,
    int seg,
    const std::vector<std::pair<int, int>>& prev2_cells,
    std::vector<DistalSynapse>& distal_synapses) const {
  // Sample candidate cells without sharing a random generator across tasks.
  if (prev2_cells.empty()) {
    return;
  }
  if (cfg_.unique_sequence_targets) {
    const auto base = idx_cell_seg(origin_col, origin_cell, seg) * cfg_.max_synapses_per_segment;
    sequence_pooler::sample_distinct_targets(prev2_cells, nullptr, &distal_synapses[base],
        cfg_.max_synapses_per_segment, cfg_.new_syn_permanence, base + time_step);
    return;
  }
  for (int syn = 0; syn < cfg_.max_synapses_per_segment; ++syn) {
    const std::uint64_t seed =
        (static_cast<std::uint64_t>(time_step) << 32) ^
        (static_cast<std::uint64_t>(origin_col) * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<std::uint64_t>(origin_cell) * 0xbf58476d1ce4e5b9ULL) ^
        (static_cast<std::uint64_t>(seg) * 0x94d049bb133111ebULL) ^
        static_cast<std::uint64_t>(syn);
    const std::size_t pick = deterministic_pick(seed, prev2_cells.size());
    const auto& tgt = prev2_cells[pick];
    const std::size_t idx = idx_distal_synapse(static_cast<std::size_t>(origin_col),
                                               static_cast<std::size_t>(origin_cell),
                                               static_cast<std::size_t>(seg),
                                               static_cast<std::size_t>(syn),
                                               static_cast<std::size_t>(cfg_.cells_per_column),
                                               static_cast<std::size_t>(cfg_.max_segments_per_cell),
                                               static_cast<std::size_t>(cfg_.max_synapses_per_segment));
    distal_synapses[idx] = DistalSynapse{tgt.first, tgt.second, cfg_.new_syn_permanence};
  }
}

void TemporalPoolerCalculator::update_distal(int time_step,
                                            const std::vector<std::pair<int, int>>& new_learn_cells_list,
                                            const std::vector<int>& learn_cells_time,
                                            const std::vector<int>& predict_cells_time,
                                            const std::vector<int>& active_cells_time,
                                            const std::vector<int>& active_segs_time,
                                            const std::vector<int>& burst_cols_time,
                                            std::vector<DistalSynapse>& distal_synapses,
                                            const std::vector<int>& learn_segs_time) {
  assert(static_cast<int>(learn_cells_time.size()) == cfg_.num_columns * cfg_.cells_per_column * 2);
  assert(static_cast<int>(predict_cells_time.size()) == cfg_.num_columns * cfg_.cells_per_column * 2);
  assert(static_cast<int>(active_cells_time.size()) == cfg_.num_columns * cfg_.cells_per_column * 2);
  assert(static_cast<int>(active_segs_time.size()) == cfg_.num_columns * cfg_.cells_per_column * cfg_.max_segments_per_cell);
  assert(learn_segs_time.empty() || learn_segs_time.size() == active_segs_time.size());
  assert(static_cast<int>(burst_cols_time.size()) == cfg_.num_columns * 2);

  const std::size_t distal_size = static_cast<std::size_t>(cfg_.num_columns) * cfg_.cells_per_column *
                                  cfg_.max_segments_per_cell * cfg_.max_synapses_per_segment;
  assert(distal_synapses.size() == distal_size);

  if (cfg_.seq_permanence_inc <= 0.0f) {
    previous_confirmed_.clear();
    // Still update the learning-entry log to keep internal state consistent.
    if (!cfg_.unique_sequence_targets) update_new_learn_cells_time(time_step, new_learn_cells_list, learn_cells_time);
    std::fill(last_active_predict_support_by_column_.begin(),
              last_active_predict_support_by_column_.end(),
              0);
    last_active_predict_support_time_ = time_step;
    return;
  }

  // Step A: update learning-entry tracking and build the prev2 set/list.
  if (!cfg_.unique_sequence_targets) update_new_learn_cells_time(time_step, new_learn_cells_list, learn_cells_time);

  std::vector<std::pair<int, int>> prev2_cells;
  std::vector<std::pair<int, int>> confirmed;
  if (cfg_.unique_sequence_targets) {
    if (last_active_predict_support_time_ == time_step - 1) prev2_cells.swap(previous_confirmed_);
    // Pool only cells whose predictions the current input confirmed.
    // Never fill a sparse group with unrelated entries from older steps.
    for (const auto& cc : new_learn_cells_list) {
      if (check_cell_active_predict(active_cells_time, predict_cells_time, burst_cols_time,
                                    cc.first, cc.second, time_step)) confirmed.push_back(cc);
    }
  } else {
    prev2_cells = get_prev2_new_learn_cells(time_step, active_cells_time, cfg_.max_synapses_per_segment);
  }

  std::unordered_set<int> prev2_set;
  prev2_set.reserve(prev2_cells.size() * 2u);
  for (const auto& cc : prev2_cells) {
    prev2_set.insert(idx_cell_flat(cc.first, cc.second));
  }
  // Step B: per-cell updates (parallel and race-free).
  const int num_cells = cfg_.num_columns * cfg_.cells_per_column;
  std::vector<uint8_t> cell_support(static_cast<std::size_t>(num_cells), 0);
  tf::Taskflow taskflow;

  taskflow.for_each_index(0, num_cells, 1, [&](int flat) {
    const int col = flat / cfg_.cells_per_column;
    const int cell = flat % cfg_.cells_per_column;

    const bool active_predict = check_cell_active_predict(
        active_cells_time, predict_cells_time, burst_cols_time, col, cell, time_step);
    if (active_predict) {
      cell_support[static_cast<std::size_t>(flat)] = 1;
    }
    // Learn persistence only after observing the same learning cell on
    // both sides of a transition. One prediction alone cannot establish it.
    const bool persisted = prev2_set.count(flat) && check_cell_time(learn_cells_time, col, cell, time_step)
        && !check_column_time(burst_cols_time, col, time_step);
    if (cfg_.unique_sequence_targets ? persisted : active_predict) {
      const auto [best_seg, matched] = select_pooling_segment(
          distal_synapses, prev2_set, active_segs_time, learn_segs_time, col, cell);
      if (best_seg < 0) return;
      if (cfg_.unique_sequence_targets && !matched) {
        // A fired segment with enough reinforced targets can still
        // predict a different context. Skip this unrelated replacement.
        const int index = idx_cell_seg(col, cell, best_seg);
        if (active_segs_time[index] >= 0) {
          const auto first = distal_synapses.begin() +
              static_cast<std::size_t>(index) * cfg_.max_synapses_per_segment;
          const auto reinforced = std::count_if(first, first + cfg_.max_synapses_per_segment,
              [&](const DistalSynapse& s) { return s.perm > cfg_.new_syn_permanence; });
          if (reinforced > cfg_.min_num_syn_threshold) return;
        }
      }
      if (matched) {
        // Reinforce the best-matching segment:
        // - Increment permanence for synapses whose targets are in the prev2 learning-cell
        //   context used to select this segment.
        // - Decrement permanence for synapses outside that context (they are not
        //   contributing to this temporal-pooling match and should gradually weaken).
        // - Replace dead synapses (permanence <= 0) with new synapses targeting recent
        //   learning cells, so the segment adapts to the current temporal context.
        for (int syn = 0; syn < cfg_.max_synapses_per_segment; ++syn) {
          const std::size_t idx =
              idx_distal_synapse(static_cast<std::size_t>(col),
                                 static_cast<std::size_t>(cell),
                                 static_cast<std::size_t>(best_seg),
                                 static_cast<std::size_t>(syn),
                                 static_cast<std::size_t>(cfg_.cells_per_column),
                                 static_cast<std::size_t>(cfg_.max_segments_per_cell),
                                 static_cast<std::size_t>(cfg_.max_synapses_per_segment));
          const DistalSynapse s = distal_synapses[idx];
          const int target_key = idx_cell_flat(s.target_col, s.target_cell);
          if (cfg_.unique_sequence_targets && s.perm <= 0) continue;
          if (prev2_set.find(target_key) != prev2_set.end()) {
            float p = distal_synapses[idx].perm + cfg_.seq_permanence_inc;
            distal_synapses[idx].perm = (p > 1.0f) ? 1.0f : p;
          } else if (s.perm > 0.0f && cfg_.seq_permanence_dec > 0.0f) {
            float p = distal_synapses[idx].perm - cfg_.seq_permanence_dec;
            distal_synapses[idx].perm = (p < 0.0f) ? 0.0f : p;
          }

          // Replace dead synapses with new connections to recent learning cells.
          if (!cfg_.unique_sequence_targets && distal_synapses[idx].perm <= 0.0f && !prev2_cells.empty()) {
            const std::uint64_t seed =
                static_cast<std::uint64_t>(col) * 1315423911u +
                static_cast<std::uint64_t>(cell) * 2654435761u +
                static_cast<std::uint64_t>(best_seg) * 97531u +
                static_cast<std::uint64_t>(syn) * 1013904223u +
                static_cast<std::uint64_t>(time_step);
            const std::size_t pick = deterministic_pick(splitmix64(seed), prev2_cells.size());
            const auto& tgt = prev2_cells[pick];
            distal_synapses[idx] = DistalSynapse{tgt.first, tgt.second, cfg_.new_syn_permanence};
          }
        }
        if (cfg_.unique_sequence_targets) {
          const auto base = idx_cell_seg(col, cell, best_seg) * cfg_.max_synapses_per_segment;
          auto* segment = &distal_synapses[base];
          sequence_pooler::sample_distinct_targets(prev2_cells, segment, segment,
              cfg_.max_synapses_per_segment, cfg_.new_syn_permanence, base + time_step);
        }
        // GUI diagnostic only. This value does not affect learning.
        last_distal_update_time_[
            static_cast<std::size_t>(idx_cell_seg(col, cell, best_seg))] =
            time_step;
      } else if (!prev2_cells.empty()) {
        overwrite_segment_with_prev2(time_step, col, cell, best_seg, prev2_cells, distal_synapses);
        last_distal_update_time_[idx_cell_seg(col, cell, best_seg)] = time_step;
      }
    }
  }).name("temporal_pooler_update_distal_for_each_cell");

  executor_.run(taskflow).wait();

  std::fill(last_active_predict_support_by_column_.begin(), last_active_predict_support_by_column_.end(), 0);
  previous_confirmed_.swap(confirmed);
  for (int flat = 0; flat < num_cells; ++flat) {
    if (cell_support[static_cast<std::size_t>(flat)] == 0) {
      continue;
    }
    const int col = flat / cfg_.cells_per_column;
    last_active_predict_support_by_column_[col] |= cell_support[flat];
    if (!check_cell_time(active_cells_time, col, flat % cfg_.cells_per_column, time_step - 1)) {
      last_new_predicted_win_[col] = time_step;
      if (cfg_.unique_sequence_targets) successors_[flat].entry = time_step;
    }
  }
  last_active_predict_support_time_ = time_step;
}

} // namespace temporal_pooler

