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
  if (cfg_.use_repeat_context && !cfg_.unique_sequence_targets) {
    throw std::invalid_argument("use_repeat_context requires unique_sequence_targets");
  }
  if (cfg_.learn_disjoint_inputs && !cfg_.use_repeat_context) {
    throw std::invalid_argument("learn_disjoint_inputs requires use_repeat_context");
  }
  assert(cfg_.num_columns > 0);
  assert(cfg_.cells_per_column > 0);
  assert(cfg_.max_segments_per_cell > 0);
  assert(cfg_.max_synapses_per_segment > 0);
  assert(cfg_.num_pot_synapses > 0);

  const int num_cells = cfg_.num_columns * cfg_.cells_per_column;
  last_distal_update_time_.assign(
      num_cells * cfg_.max_segments_per_cell, -1);
  last_active_predict_support_by_column_.assign(cfg_.num_columns, 0);
  last_new_predicted_win_.assign(cfg_.num_columns, -1);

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

namespace {

// A continuation confirms an earlier prediction without predicting the
// current input. Keep these two sources of evidence separate.
enum Support { Predicted = 1, Continued = 2, Retained = 4 };

struct InputEvidence {
  int previous = 0;
  int connected = 0;
  int current = 0;

  bool established() const { return 2 * connected > previous; }
};

using Group = std::vector<std::pair<int, int>>;

bool contains_column(const Group& group, int col) {
  return std::any_of(group.begin(), group.end(),
                     [col](const auto& cc) { return cc.first == col; });
}

bool share_column(const Group& a, const Group& b) {
  for (const auto& cc : a) {
    if (contains_column(b, cc.first)) return true;
  }
  return false;
}

}  // namespace

bool TemporalPoolerCalculator::learn_previous_input(
    int time, const std::vector<int>& inputs, const std::vector<float>& permanence,
    float threshold) const {
  const auto& groups = recent_learning_;
  if (previous_input_time_ != time - 1 || previous_inputs_.empty() ||
      groups[4].empty() || groups[3].empty() || groups[2].empty() ||
      groups[1].empty() || groups[0].empty()) return false;

  // The group at t-2 must be disjoint from its two neighbours on each side.
  for (int age : {0, 1, 3, 4}) {
    if (share_column(groups[2], groups[age])) return false;
  }

  // Compare both inputs on the previous winners' receptive fields.
  std::size_t connected = 0, previous = 0, potential = 0;
  int returns = 0, carried = 0;
  std::unordered_set<int> counted;
  for (const auto& cc : groups[1]) {
    if (!counted.insert(cc.first).second) continue;
    // Sparse overlap with t-3 need not prevent a pool from forming.
    // Stop this exception once more than two column pairs repeat.
    returns += contains_column(groups[3], cc.first);
    carried += contains_column(groups[0], cc.first);
    if (returns && returns + carried > 2) return false;
    const std::size_t base = static_cast<std::size_t>(cc.first) * cfg_.num_pot_synapses;
    for (int syn = 0; syn < cfg_.num_pot_synapses; ++syn) {
      const auto idx = base + syn;
      previous += previous_inputs_[idx] == 1;
      connected += previous_inputs_[idx] && permanence[idx] > threshold;
      potential += inputs[idx] == 1;
    }
  }
  if (connected > potential) return true;

  // Bootstrap a first shared winner only when the previous pattern is
  // denser and mostly connected. Once columns repeat, use the stricter
  // comparison above to avoid merging already established pools.
  if (returns || carried || previous <= potential || 2 * connected <= previous) return false;

  // All current learning columns must have been correctly predicted.
  // A majority must already connect to every active bit in their field.
  counted.clear();
  std::size_t complete = 0;
  for (const auto& cc : groups[0]) {
    const int col = cc.first;
    if (!counted.insert(col).second) continue;
    if (!(last_active_predict_support_by_column_[col] & Predicted)) return false;
    const auto base = static_cast<std::size_t>(col) * cfg_.num_pot_synapses;
    int active = 0, matches = 0;
    for (int syn = 0; syn < cfg_.num_pot_synapses; ++syn) {
      const auto idx = base + syn;
      if (inputs[idx] != 1) continue;
      ++active;
      matches += permanence[idx] > threshold;
    }
    complete += active > 0 && matches == active;
  }
  return 2 * complete > counted.size();
}

// Increase proximal permanence for columns supported by distal temporal pooling.
//
// Sources of evidence:
// - Current active-predict support from update_distal(support_time). This
//   reinforces columns that were predicted and became active.
// - If col_active01 and predict_cells_time are provided, a
//   column that is not active now is reinforced when it was segment-backed
//   predictive at support_time - 1. This teaches the column the current input
//   so it can win for it later without bursting.
//
// - A predicted winner can also learn the last input after disjoint
//   groups. A confirmed continuation can maintain connections to the
//   previous input. Neither operation changes inhibition directly.
//
// Those optional arguments are required for the second source because they identify
// which columns are active now and which predictions had active segment evidence.
TemporalPoolerCalculator::ProximalUpdateStats TemporalPoolerCalculator::update_proximal(
    int support_time,
    const std::vector<int>& col_pot_inputs01,
    std::vector<float>& col_syn_perm,
    const std::vector<uint8_t>* col_active01,
    const std::vector<int>* predict_cells_time, float connected_perm) {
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
  const float threshold = connected_perm < 0 ? cfg_.connect_permanence : connected_perm;
  const bool extend = cfg_.learn_disjoint_inputs &&
                      learn_previous_input(support_time, col_pot_inputs01, col_syn_perm, threshold);
  const auto& groups = recent_learning_;
  const bool can_retain = cfg_.learn_disjoint_inputs && !previous_inputs_.empty() &&
      previous_input_time_ == support_time - 1 && !groups[2].empty() &&
      !share_column(groups[2], groups[1]) && !share_column(groups[2], groups[0]);
  const auto evidence = [&](int col) {
    InputEvidence bits;
    const auto base = static_cast<std::size_t>(col) * cfg_.num_pot_synapses;
    for (int syn = 0; syn < cfg_.num_pot_synapses; ++syn) {
      const auto idx = base + syn;
      bits.previous += previous_inputs_[idx] == 1;
      bits.current += col_pot_inputs01[idx] == 1;
      bits.connected += previous_inputs_[idx] && col_syn_perm[idx] > threshold;
    }
    return bits;
  };

  // Once a pair shares a winner, avoid recruiting several established
  // columns together through a partial match. Count columns, not cells.
  // Decide before changing any permanence in the parallel update.
  int candidates = 0;
  if (extend && share_column(groups[0], groups[1])) {
    std::unordered_set<int> checked;
    for (const auto& cc : groups[0]) {
      const int col = cc.first;
      const int flags = last_active_predict_support_by_column_[col];
      if (!(flags & Predicted) || !(flags & Retained) ||
          contains_column(groups[1], col) || !checked.insert(col).second) continue;
      const auto bits = evidence(col);
      if (bits.established() && bits.connected < bits.previous) ++candidates;
      if (candidates == 2) break;
    }
  }

  std::vector<ProximalUpdateStats> per_column_stats(static_cast<std::size_t>(n));
  tf::Taskflow taskflow;
  taskflow.for_each_index(0, n, 1, [&](int col) {
    const int support = last_active_predict_support_by_column_[static_cast<std::size_t>(col)];
    const bool active_now = can_check_prev_predict &&
                            ((*col_active01)[static_cast<std::size_t>(col)] == 1);

    // The column was predicted for this timestep (a cell was predictive at
    // t-1) but lost inhibition. Learn the current input so the column can win
    // for it later. ActiveCellsCalculator looks for the same t-1 prediction
    // when the column later wins, so that win does not burst in this context.
    // Prediction at t is not used here: it forecasts t+1, not the current input.
    const bool prev_predict_lost =
        can_check_prev_predict && !active_now &&
        column_has_temporal_support(*predict_cells_time, col, support_time - 1);
    // Proximal synapses belong to the column. Once any cell in the column was
    // correctly predicted and became active, apply one column-level increase.
    // Do not make the increase depend on the number of matching cells.
    const float active_predict_strength =
        (support & Predicted) ? cfg_.active_predict_proximal_scale : 0.0f;
    // A new predicted win confirms the context. A carried winner or a
    // prediction alone can still extend a pool, but learns more slowly.
    const bool new_win = last_new_predicted_win_[col] == support_time - 1;
    const float prev_predict_strength =
        prev_predict_lost ? cfg_.prev_predict_proximal_scale * (new_win ? 1.0f : 0.5f) : 0.0f;
    const float total_strength =
        active_predict_strength + prev_predict_strength;
    const bool backward = extend && (support & Predicted);
    const bool continuation = can_retain && new_win && (support & Continued);
    if (!backward && !continuation && total_strength <= 0.0f) return;
    const float inc = cfg_.spatial_permanence_inc * total_strength;
    const std::size_t base =
        static_cast<std::size_t>(col) * static_cast<std::size_t>(cfg_.num_pot_synapses);
    // A confirmed continuation can maintain an earlier input but never
    // create a connection. Apply the same limit to previously retained
    // columns when several partial matches are competing for a pair.
    bool grow = backward;
    bool maintain = false;
    const bool limit_growth = backward && candidates >= 2 && (support & Retained);
    if (continuation || limit_growth) {
      const auto bits = evidence(col);
      if (continuation && bits.established() && bits.previous > bits.current) {
        maintain = true;
        last_active_predict_support_by_column_[col] |= Retained;
      }
      if (limit_growth && bits.established()) {
        grow = false;
        maintain = true;
      }
      if (!grow && !maintain && total_strength <= 0.0f) return;
    }
    auto& local = per_column_stats[static_cast<std::size_t>(col)];
    local.reinforced_columns = 1;

    // Count a shared input only once, even if it earned both increments.
    for (int syn = 0; syn < cfg_.num_pot_synapses; ++syn) {
      const std::size_t idx = base + static_cast<std::size_t>(syn);
      const bool previous = (grow || (maintain && col_syn_perm[idx] > threshold)) &&
                            previous_inputs_[idx];
      const float delta = (previous ? cfg_.spatial_permanence_inc : 0.0f) +
                          (col_pot_inputs01[idx] == 1 ? inc : 0.0f);
      if (delta <= 0.0f) continue;
      ++local.reinforced_inputs;
      const float after = std::min(1.0f, col_syn_perm[idx] + delta);
      if (col_syn_perm[idx] <= threshold && after > threshold) ++local.newly_connected;
      local.permanence_delta += after - col_syn_perm[idx];
      col_syn_perm[idx] = after;
    }
  }).name("temporal_pooler_update_proximal_for_each_column");

  executor_.run(taskflow).wait();

  if (cfg_.learn_disjoint_inputs) {
    previous_inputs_.assign(col_pot_inputs01.begin(), col_pot_inputs01.end());
    previous_input_time_ = support_time;
  }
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
    int origin_col, int origin_cell, bool consecutive) const {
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
    // Ordinary writes break never-fired ties at the first slot. Put
    // consecutive wins at the other end so their cue can survive an
    // unrelated write before it has had a chance to fire.
    if (cfg_.learn_disjoint_inputs && consecutive && active_segs_time[base + seg] < 0) {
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
    if (cfg_.use_repeat_context) {
      for (auto& group : recent_learning_) group.clear();
    }
    // Still update the learning-entry log to keep internal state consistent.
    update_new_learn_cells_time(time_step, new_learn_cells_list, learn_cells_time);
    std::fill(last_active_predict_support_by_column_.begin(),
              last_active_predict_support_by_column_.end(),
              0);
    last_active_predict_support_time_ = time_step;
    return;
  }

  // Step A: update learning-entry tracking and build the prev2 set/list.
  update_new_learn_cells_time(time_step, new_learn_cells_list, learn_cells_time);

  // Sequence memory learns from t-1. For a repeat, go two steps before
  // the earlier win, so a single group can support the whole segment.
  // When a winner carries over from t-1, new winners can learn the same
  // transition from t-2. Otherwise keep the usual entry-based context.
  std::vector<int> repeat_gap;
  bool carried = false;
  if (cfg_.use_repeat_context) {
    if (last_active_predict_support_time_ != time_step - 1) {
      for (auto& group : recent_learning_) group.clear();
    }
    std::rotate(recent_learning_.rbegin(), recent_learning_.rbegin() + 1, recent_learning_.rend());
    recent_learning_[0] = new_learn_cells_list;
    repeat_gap.assign(cfg_.num_columns, 0);
    // If the same majority of columns learned at t-3 and t-2, a column
    // returning from either group can use the start of that run. Count
    // distinct columns, since several learning cells can share a column.
    std::unordered_set<int> older, newer;
    for (const auto& cc : recent_learning_[3]) older.insert(cc.first);
    for (const auto& cc : recent_learning_[2]) newer.insert(cc.first);
    const auto shared = std::count_if(newer.begin(), newer.end(),
                                     [&](int col) { return older.count(col) != 0; });
    const bool joined = !recent_learning_[5].empty() &&
                        static_cast<std::size_t>(shared) > std::max(older.size(), newer.size()) / 2;
    // A separate repeat can also span an intervening input. For A B A C B,
    // the second A confirms a return. If no nearer group explains the
    // current winners, the returning B can use the context before A.
    const auto& g = recent_learning_;
    const bool interleaved = !g[5].empty() && !g[1].empty() && shared == 0 &&
        share_column(g[0], g[3]) && share_column(g[2], g[4]) &&
        !share_column(g[0], g[1]) && !share_column(g[0], g[2]) &&
        !share_column(g[1], g[2]) && !share_column(g[1], g[3]) &&
        !share_column(g[3], g[4]);
    if (joined || interleaved) {
      for (int col : older) repeat_gap[col] = 3;
    }
    for (int col : newer) repeat_gap[col] = joined ? 3 : 2;
    // An uninterrupted win takes precedence over a return after a gap.
    for (const auto& cc : recent_learning_[1]) repeat_gap[cc.first] = 1;
    carried = std::any_of(new_learn_cells_list.begin(), new_learn_cells_list.end(),
                          [&](const auto& cc) { return repeat_gap[cc.first] == 1; });
  }

  LearningGroup entries;
  if (!carried) {
    entries = get_prev2_new_learn_cells(time_step, active_cells_time, cfg_.max_synapses_per_segment);
  }
  const auto& fallback = carried ? recent_learning_[2] : entries;
  std::array<std::unordered_set<int>, 4> contexts;
  for (int gap = 0; gap <= (cfg_.use_repeat_context ? 3 : 0); ++gap) {
    const auto& group = gap ? recent_learning_[gap + 2] : fallback;
    auto& keys = contexts[gap];
    keys.reserve(group.size() * 2u);
    for (const auto& cc : group) keys.insert(idx_cell_flat(cc.first, cc.second));
  }

  // A carried winner may have no prediction for the second input.
  // Require another correctly predicted winner to confirm the transition.
  const bool confirmed_transition = cfg_.learn_disjoint_inputs && carried &&
      !recent_learning_[2].empty() &&
      contexts[1].size() > static_cast<std::size_t>(cfg_.min_num_syn_threshold) &&
      std::any_of(new_learn_cells_list.begin(), new_learn_cells_list.end(), [&](const auto& cc) {
        return repeat_gap[cc.first] != 1 && check_cell_active_predict(
            active_cells_time, predict_cells_time, burst_cols_time, cc.first, cc.second, time_step);
      });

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
      cell_support[static_cast<std::size_t>(flat)] = Predicted;
    }

    // Only the first continuation of the same predicted cell can learn
    // from the earlier group. It can maintain the earlier input but
    // grants neither a new prediction nor credit for the current input.
    const bool first_continuation = !active_predict && confirmed_transition &&
        repeat_gap[col] == 1 &&
        check_cell_time(active_cells_time, col, cell, time_step) &&
        check_cell_time(active_cells_time, col, cell, time_step - 1) &&
        !contains_column(recent_learning_[2], col) &&
        check_cell_time(learn_cells_time, col, cell, time_step) &&
        check_cell_time(learn_cells_time, col, cell, time_step - 1) &&
        !check_column_time(burst_cols_time, col, time_step) &&
        !check_column_time(burst_cols_time, col, time_step - 1) &&
        check_cell_predict(predict_cells_time, col, cell, time_step - 2);
    if (first_continuation) cell_support[flat] = Continued;
    if (active_predict || first_continuation) {
      const int gap = cfg_.use_repeat_context ? repeat_gap[col] : 0;
      const auto& prev2_cells = gap ? recent_learning_[gap + 2] : fallback;
      const auto& prev2_set = contexts[gap];
      const auto [best_seg, matched] = select_pooling_segment(
          distal_synapses, prev2_set, active_segs_time, learn_segs_time, col, cell, gap == 1);
      if (best_seg < 0) return;
      if (cfg_.use_repeat_context && !matched) {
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

  // Evidence for this step expires immediately. Retention history
  // lasts for one uninterrupted run of pooling updates.
  const bool consecutive = last_active_predict_support_time_ == time_step - 1 &&
                           previous_input_time_ == time_step - 1;
  for (int& flags : last_active_predict_support_by_column_) {
    flags = consecutive ? (flags & Retained) : 0;
  }
  for (int flat = 0; flat < num_cells; ++flat) {
    if (cell_support[static_cast<std::size_t>(flat)] == 0) {
      continue;
    }
    const int col = flat / cfg_.cells_per_column;
    last_active_predict_support_by_column_[col] |= cell_support[flat];
    if (cell_support[flat] != Predicted) continue;
    if (!check_cell_time(active_cells_time, col, flat % cfg_.cells_per_column, time_step - 1)) {
      last_new_predicted_win_[col] = time_step;
    }
  }
  last_active_predict_support_time_ = time_step;
}

} // namespace temporal_pooler

