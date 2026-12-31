#pragma once

#include <array>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

#include <taskflow/taskflow.hpp>

#include <htm_flow/sequence_pooler/sequence_types.hpp>

namespace temporal_pooler {

// Temporal pooler (ported from `HTM/src/HTM_calc/np_temporal.py`).
//
// Responsibilities:
// - Proximal temporal pooling: update proximal permanence values using *previous* and
//   *current* potential-input activity. Burst-created cell activity is not
//   treated as a correct prediction.
// - Distal temporal pooling: reinforce/create distal segments for "active
//   predictive" cells. The temporal pooler never sets predictive state; only
//   PredictCellsCalculator does.
class TemporalPoolerCalculator {
public:
  struct Config {
    // --- Shape / topology ---
    int num_columns = 0;
    int cells_per_column = 0;
    int max_segments_per_cell = 0;
    int max_synapses_per_segment = 0;
    int num_pot_synapses = 0;

    // --- Learning rates ---
    // The value by which proximal (column) synapse permanence values change by in the temporal pooler.
    float spatial_permanence_inc = 0.0f;
    // Scale proximal TP reinforcement for columns that are active now and had
    // a cell predictive at t-1. This makes an existing input-to-column mapping
    // stronger. It cannot add a new input to the column because it only fires
    // for columns that already won.
    float active_predict_proximal_scale = 0.25f;
    // Scale proximal TP reinforcement for columns that had a cell predictive
    // at t-1 but did not win inhibition at t. Give full credit after a
    // new, correctly predicted activation at t-1 and half credit otherwise.
    // This is the path that lets one column win across several sequence
    // positions. ActiveCellsCalculator looks for the same t-1 prediction when
    // a column becomes active to decide whether it bursts, so when the column
    // later wins in this context it does not burst.
    //
    // Predictive at t-1 implies a segment was active at t-1:
    // PredictCellsCalculator only marks a cell predictive after stamping one
    // of its segments at that timestep. The pooler therefore does not check
    // `active_segs_time` for prediction evidence. It cannot: that tensor holds
    // one stamp per segment, and by the time the pooler runs at t a segment
    // that fired at both t-1 and t has had its t-1 stamp overwritten.
    //
    // "prev" names the time of the evidence, not a pooling direction. The path
    // extends a column's input set both forwards and backwards. For a sequence
    // A, B, C:
    //   - Forwards: a column wins B. `update_distal` gives it a TP segment
    //     onto the other cells active for B. Next time B appears the segment
    //     fires and predicts the column for C. The column loses C and this
    //     path teaches it C.
    //   - Backwards: a column wins C. Its sequence segment connects to cells
    //     for B. Once other columns pool over A and B, some of those cells are
    //     also active for A, so the segment fires at A and predicts the column
    //     for B. The column loses B and this path teaches it B.
    float prev_predict_proximal_scale = 0.0f;
    // The value by which distal (cell) synapse permanence values are incremented for active synapses.
    float seq_permanence_inc = 0.0f;
    // The value by which distal (cell) synapse permanence values are decremented for inactive synapses
    // (synapses whose target cell is NOT active when the segment is reinforced).
    // When a synapse's permanence decays to 0, it is replaced with a new synapse targeting a recent
    // learning cell, keeping segments tuned to the current temporal context.
    float seq_permanence_dec = 0.0f;

    // --- Thresholds / permanence constants ---
    // More than this many synapses in a segment must be "active" for that segment to be considered
    // a best-matching segment (for reinforcement / selection).
    int min_num_syn_threshold = 0;
    // The starting permanence for newly created distal synapses.
    float new_syn_permanence = 0.0f;
    // The minimum permanence required for a distal synapse to be considered connected.
    float connect_permanence = 0.0f;
    bool unique_sequence_targets = false;
    bool use_repeat_context = false;  // Use a single earlier group when a column wins again.
    bool learn_disjoint_inputs = false;  // Allow backward proximal learning after disjoint groups.
  };

  explicit TemporalPoolerCalculator(const Config& cfg);

  // -----------------------------------------------------------------------------
  // update_distal (ported from python `updateDistalTempPool`)
  //
  // Update distal synapses (cell synapses) such that:
  //   - If a cell is "active predictive" (predictive at t-1, active at t, and
  //     its column is not bursting at t),
  //     then reinforce a best-matching segment (based on the "prev2" learning
  //     cells), otherwise try the oldest available segment. Repeat context
  //     protects fired, reinforced segments from replacement. Never change
  //     a segment claimed by sequence memory.
  //   - With learn_disjoint_inputs, the first continuation of a predicted
  //     cell can learn distally when a new, independently predicted winner
  //     confirms the transition. Only the earlier input may earn retention credit.
  //   - If `seq_permanence_inc <= 0` (distal permanence increases disabled),
  //     update learning-entry tracking and support counts only.
  //
  // "prev2" is a list of candidate targets, not a snapshot at t-2.
  // Start with cells entering learning at t. Skip cells active at t-1.
  // Include older entries if needed to fill the segment. These cells may
  // never be active together, so a full segment need not fire on replay.
  //
  // Inputs:
  //   1. time_step
  //      Current timestep (monotonically increasing int).
  //
  //   2. new_learn_cells_list
  //      Variable-length list of cells currently in the learning state for this timestep.
  //      Elements are (col, cell).
  //
  //   3. learn_cells_time
  //      Time-history tensor: last two timesteps each cell was in the learning state.
  //      Shape: (num_columns, cells_per_column, 2).
  //
  //   4. predict_cells_time
  //      Time-history tensor: last two timesteps each cell was in the predictive state.
  //      Shape: (num_columns, cells_per_column, 2).
  //
  //   5. active_cells_time
  //      Time-history tensor: last two timesteps each cell was active.
  //      Shape: (num_columns, cells_per_column, 2).
  //
  //   6. active_segs_time
  //      Segment time-history: last timestep each segment was active (sequence segment).
  //      Shape: (num_columns, cells_per_column, max_segments_per_cell).
  //      Used only to pick the least recently used segment to overwrite. It is
  //      not used as prediction evidence; see `prev_predict_proximal_scale`.
  //
  //   7. burst_cols_time
  //      Time-history tensor: last two timesteps each column was bursting.
  //      Shape: (num_columns, 2).
  //      Cells activated by a current burst cannot authorize temporal-pooling
  //      distal or proximal learning.
  //
  //   8. distal_synapses
  //      Distal synapse tensor (flattened 5D):
  //        distal_synapses[col][cell][seg][syn] == {target_col, target_cell, perm}
  //      Shape: (num_columns, cells_per_column, max_segments_per_cell, max_synapses_per_segment).
  //      NOTE: this function MUTATES it (reinforcement / segment overwrite).
  //
  //   9. learn_segs_time
  //      Last sequence-memory allocation or match per segment. A non-negative
  //      entry reserves that slot. Omit only for a standalone pooler.
  //
  // State updated:
  //   - new_learn_cells_time_ / learn_entry_log_ (used to derive prev2 learning cells)
  //   - active-predict support by column (used by update_proximal)
  // -----------------------------------------------------------------------------
  void update_distal(int time_step,
                     const std::vector<std::pair<int, int>>& new_learn_cells_list,
                     const std::vector<int>& learn_cells_time,
                     const std::vector<int>& predict_cells_time,
                     const std::vector<int>& active_cells_time,
                     const std::vector<int>& active_segs_time,
                     const std::vector<int>& burst_cols_time,
                     std::vector<sequence_pooler::DistalSynapse>& distal_synapses,
                     const std::vector<int>& learn_segs_time = {});

  // -----------------------------------------------------------------------------
  // update_proximal
  //
  // Update proximal synapses (column synapses) using temporal-pooling support
  // recorded by `update_distal()`. This is the active proximal-learning path used
  // by HTMLayer.
  //
  // Proximal permanence can be increased in three cases:
  //   a. A column has active-predict support from `update_distal(support_time)`.
  //      Increase active proximal inputs by
  //      `spatial_permanence_inc * active_predict_proximal_scale`.
  //      One or more correctly predicted active cells authorize one increase.
  //      This reinforces columns that were predicted and became active.
  //   b. If `col_active01` and `predict_cells_time` are provided, a column
  //      that is not active at `support_time` is reinforced when a cell in it
  //      was predictive at `support_time - 1`.
  //      Add `spatial_permanence_inc * prev_predict_proximal_scale`, halved
  //      unless a correctly predicted cell became newly active at t-1.
  //      This teaches the column the current input. When the column later wins
  //      for this input in the same context, ActiveCellsCalculator finds the
  //      same prediction at t-1 and the column does not burst.
  //      Case b extends pooling in both directions. See the note on
  //      `prev_predict_proximal_scale` in Config.
  //
  //   c. With learn_disjoint_inputs, a correctly predicted winner may
  //      learn the previous input after two steps without a recent repeat.
  //      A confirmed first continuation can also maintain existing connections
  //      to a denser previous input. It earns no credit for the current input.
  //      When multiple previously retained columns partially match the
  //      earlier pattern, backward credit can be limited to connected bits.
  //      This uses the layer's proximal connection threshold.
  //
  // Those optional arguments are needed for case b: they tell this function
  // which columns are active now and which columns were predicted.
  //
  // Inputs:
  //   1. support_time
  //      Current timestep. Must match the last call to `update_distal()` for
  //      active-predict support to be used.
  //
  //   2. col_pot_inputs01
  //      A 2D tensor (flattened) storing for each column's potential proximal
  //      synapses whether its input endpoint is currently active.
  //      Shape: (num_columns, num_pot_synapses). Values: 0/1.
  //
  //   3. col_syn_perm
  //      A 2D tensor (flattened) storing proximal permanence values. Updated
  //      in-place for supported columns and eligible proximal inputs.
  //      Shape: (num_columns, num_pot_synapses). Values: [0,1].
  //
  //   4. col_active01
  //      Optional current active-column bitfield. Required for case b.
  //      Shape: (num_columns). Values: 0/1.
  //
  //   5. predict_cells_time
  //      Optional predictive-cell time-history tensor. Used to find columns
  //      with a cell predictive at `support_time - 1`.
  //      Shape: (num_columns, cells_per_column, 2).
  //
  //   6. connected_perm
  //      Proximal connection threshold. Older callers that omit it use
  //      connect_permanence for the connection count.
  //
  // State used:
  //   - last_active_predict_support_by_column_ from `update_distal(support_time)`
  //
  // Output:
  //   - Updates `col_syn_perm` in-place and returns `ProximalUpdateStats`
  //     describing reinforced columns/inputs, newly connected synapses, and total
  //     permanence delta.
  // -----------------------------------------------------------------------------
  struct ProximalUpdateStats {
    int reinforced_columns = 0;
    int reinforced_inputs = 0;
    int newly_connected = 0;
    float permanence_delta = 0.0f;
  };

  ProximalUpdateStats update_proximal(
      int support_time,
      const std::vector<int>& col_pot_inputs01,
      std::vector<float>& col_syn_perm,
      const std::vector<uint8_t>* col_active01 = nullptr,
      const std::vector<int>* predict_cells_time = nullptr,
      float connected_perm = -1.0f);

  void set_min_num_syn_threshold(int threshold) { cfg_.min_num_syn_threshold = threshold; }
  void set_new_syn_permanence(float permanence) { cfg_.new_syn_permanence = permanence; }
  void set_connect_permanence(float permanence) { cfg_.connect_permanence = permanence; }
  void set_proximal_reinforcement_scales(float active_predict_scale,
                                         float prev_predict_scale) {
    cfg_.active_predict_proximal_scale = active_predict_scale;
    cfg_.prev_predict_proximal_scale = prev_predict_scale;
  }
  void set_learning_rates(float spatial_permanence_inc,
                          float seq_permanence_inc,
                          float seq_permanence_dec) {
    cfg_.spatial_permanence_inc = spatial_permanence_inc;
    cfg_.seq_permanence_inc = seq_permanence_inc;
    cfg_.seq_permanence_dec = seq_permanence_dec;
  }

  // GUI diagnostic only. This value does not affect learning.
  int last_distal_update_time(int col, int cell, int segment) const;

private:
  inline int idx_cell_time(int col, int cell, int slot) const {
    return (col * cfg_.cells_per_column + cell) * 2 + slot;
  }

  inline int idx_cell_seg(int col, int cell, int seg) const {
    return (col * cfg_.cells_per_column + cell) * cfg_.max_segments_per_cell + seg;
  }

  inline int idx_cell_flat(int col, int cell) const { return col * cfg_.cells_per_column + cell; }

  bool check_cell_time(const std::vector<int>& cells_time, int col, int cell, int time_step) const;
  bool check_column_time(const std::vector<int>& columns_time, int col, int time_step) const;
  bool column_has_temporal_support(const std::vector<int>& predict_cells_time,
                                   int col,
                                   int time_step) const;

  bool check_cell_predict(const std::vector<int>& predict_cells_time, int col, int cell, int time_step) const;

  bool check_cell_active_predict(const std::vector<int>& active_cells_time,
                                 const std::vector<int>& predict_cells_time,
                                 const std::vector<int>& burst_cols_time,
                                 int col,
                                 int cell,
                                 int time_step) const;

  void update_new_learn_cells_time(int time_step,
                                   const std::vector<std::pair<int, int>>& new_learn_cells_list,
                                   const std::vector<int>& learn_cells_time);

  std::vector<std::pair<int, int>> get_prev2_new_learn_cells(int time_step,
                                                             const std::vector<int>& active_cells_time,
                                                             int num_cells_needed) const;

  int segment_num_synapses_active_prev2(const std::vector<sequence_pooler::DistalSynapse>& distal_synapses,
                                        const std::unordered_set<int>& prev2_set,
                                        int origin_col,
                                        int origin_cell,
                                        int seg) const;

  // Returns {segment, matched}. A negative index means no slot is available.
  std::pair<int, bool> select_pooling_segment(
      const std::vector<sequence_pooler::DistalSynapse>& distal_synapses,
      const std::unordered_set<int>& prev2_set,
      const std::vector<int>& active_segs_time,
      const std::vector<int>& learn_segs_time,
      int origin_col, int origin_cell, bool consecutive) const;

  void get_segment_active_synapses(const std::vector<sequence_pooler::DistalSynapse>& distal_synapses,
                                   const std::vector<int>& active_cells_time,
                                   int time_step,
                                   int origin_col,
                                   int origin_cell,
                                   int seg,
                                   int8_t* out01) const;

  void update_distal_synapses(int origin_col,
                              int origin_cell,
                              int seg,
                              const int8_t* seg_active_syn01,
                              std::vector<sequence_pooler::DistalSynapse>& distal_synapses) const;

  void overwrite_segment_with_prev2(int time_step,
                                    int origin_col,
                                    int origin_cell,
                                    int seg,
                                    const std::vector<std::pair<int, int>>& prev2_cells,
                                    std::vector<sequence_pooler::DistalSynapse>& distal_synapses) const;

  static std::uint64_t splitmix64(std::uint64_t x);
  static std::size_t deterministic_pick(std::uint64_t seed, std::size_t mod);

  using LearningGroup = std::vector<std::pair<int, int>>;
  // Current learning cells and five preceding steps, owned by this layer.
  std::array<LearningGroup, 6> recent_learning_;
  // One byte per potential synapse, allocated only for disjoint learning.
  std::vector<uint8_t> previous_inputs_;
  int previous_input_time_ = -1;
  bool learn_previous_input(int time, const std::vector<int>& inputs,
                            const std::vector<float>& permanence, float threshold) const;
  Config cfg_;

  // GUI diagnostic only. Remove this with last_distal_update_time().
  std::vector<int> last_distal_update_time_;

  // Per-column flags. Prediction and continuation expire each step.
  // Retention history survives consecutive distal and proximal updates.
  std::vector<int> last_active_predict_support_by_column_; // (num_columns)
  int last_active_predict_support_time_{-1};
  std::vector<int> last_new_predicted_win_; // Last non-burst entry per column.

  // Track last 2 timesteps when a cell first entered learning state.
  // Important: this stores *entry* timesteps only (not subsequent timesteps where the cell
  // remains learning), matching the python comment for `newLearnCellsTime`.
  std::vector<int> new_learn_cells_time_; // (num_columns, cells_per_column, 2)

  // Append-only log of learning-entry events (time_step, col, cell).
  // Python implements `getPrev2NewLearnCells` by argsorting the entire `newLearnCellsTime` tensor
  // each timestep (O(N log N)). For large grids this is expensive.
  //
  // In C++ we keep an append-only log of learning-entry events and scan it backwards to obtain
  // the most recent entries. This preserves the intent (most-recent learning-entry cells) while
  // keeping the steady-state cost closer to O(#recent learning events).
  std::vector<std::tuple<int, int, int>> learn_entry_log_;

  mutable tf::Executor executor_;
};

} // namespace temporal_pooler

