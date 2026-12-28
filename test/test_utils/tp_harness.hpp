#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <htm_gui/runtime.hpp>

#include <htm_flow/inhibition.hpp>
#include <htm_flow/overlap.hpp>
#include <htm_flow/overlap_utils.hpp>
#include <htm_flow/sequence_pooler/active_cells.hpp>
#include <htm_flow/sequence_pooler/predict_cells.hpp>
#include <htm_flow/sequence_pooler/sequence_learning.hpp>
#include <htm_flow/sequence_pooler/sequence_types.hpp>
#include <htm_flow/spatiallearn.hpp>
#include <htm_flow/step_observer.hpp>
#include <htm_flow/temporal_pooler/temporal_pooler.hpp>

#include "test_gui.hpp"

namespace temporal_pooling_test_utils {

// -----------------------------------------------------------------------------
// End-to-end pipeline harnesses (mirror htm_flow/src/main.cpp, but deterministic)
// -----------------------------------------------------------------------------

class HtmPipelineHarness : public htm_gui::IHtmRuntime, public htm_flow::StepObservable {
public:
  struct Config {
    // Input grid shape (rows, cols)
    int input_rows = 24;
    int input_cols = 16;

    // Column grid shape (rows, cols)
    int col_rows = 12;
    int col_cols = 12;

    // Potential pool size
    int pot_h = 12;
    int pot_w = 4;

    bool center_pot_synapses = false;
    bool wrap_input = true;

    // Inhibition neighborhood
    int inhib_w = 7;
    int inhib_h = 7;
    int desired_local_activity = 6;

    // Overlap thresholds
    float connected_perm = 0.3f;
    int min_overlap = 2;
    int min_potential_overlap = 0;

    // Spatial learning
    float spatial_perm_inc = 0.05f;
    float spatial_perm_dec = 0.02f;
    float active_col_perm_dec = 0.01f;

    // Sequence pooler / TM-ish parameters
    int cells_per_column = 4;
    int max_segments_per_cell = 2;
    int max_synapses_per_segment = 10;
    int min_num_syn_threshold = 1;
    float new_syn_permanence = 0.3f;
    float connect_permanence = 0.2f;
    int activation_threshold = 3;

    // Sequence learning
    float seq_perm_inc = 0.05f;
    float seq_perm_dec = 0.02f;

    // Temporal pooler
    float temp_spatial_perm_inc = 0.05f;
    float temp_active_predict_proximal_scale = 0.25f;
    float temp_prev_predict_proximal_scale = 0.0f;
    float temp_seq_perm_inc = 0.05f;
    float temp_seq_perm_dec = 0.0f;

    // Determinism
    std::uint32_t rng_seed = 123u;
  };

  explicit HtmPipelineHarness(const Config& cfg)
      : cfg_(cfg),
        num_columns_(cfg_.col_rows * cfg_.col_cols),
        num_pot_syn_(cfg_.pot_h * cfg_.pot_w),
        overlap_calc_(cfg_.pot_w,
                     cfg_.pot_h,
                     /*columns_width=*/cfg_.col_cols,
                     /*columns_height=*/cfg_.col_rows,
                     /*input_width=*/cfg_.input_cols,
                     /*input_height=*/cfg_.input_rows,
                     cfg_.center_pot_synapses,
                     cfg_.connected_perm,
                     cfg_.min_overlap,
                     cfg_.wrap_input),
        // strictLocalActivity=true forces serial inhibition (deterministic).
        inhibition_calc_(/*width=*/cfg_.col_cols,
                         /*height=*/cfg_.col_rows,
                         /*potentialInhibWidth=*/cfg_.inhib_w,
                         /*potentialInhibHeight=*/cfg_.inhib_h,
                         /*desiredLocalActivity=*/cfg_.desired_local_activity,
                         /*minOverlap=*/cfg_.min_overlap,
                         /*minPotentialOverlap=*/cfg_.min_potential_overlap,
                         /*centerInhib=*/true,
                         /*wrapMode=*/cfg_.wrap_input,
                         /*strictLocalActivity=*/true,
                         /*debug=*/false,
                         /*useTieBreaker=*/true),
        spatial_learn_calc_(num_columns_,
                            num_pot_syn_,
                            cfg_.spatial_perm_inc,
                            cfg_.spatial_perm_dec,
                            cfg_.active_col_perm_dec),
        active_cells_calc_(sequence_pooler::ActiveCellsCalculator::Config{
            num_columns_,
            cfg_.cells_per_column,
            cfg_.max_segments_per_cell,
            cfg_.max_synapses_per_segment,
            cfg_.min_num_syn_threshold,
            cfg_.new_syn_permanence,
            cfg_.connect_permanence,
        }),
        predict_cells_calc_(sequence_pooler::PredictCellsCalculator::Config{
            num_columns_,
            cfg_.cells_per_column,
            cfg_.max_segments_per_cell,
            cfg_.max_synapses_per_segment,
            cfg_.connect_permanence,
            cfg_.activation_threshold,
        }),
        seq_learn_calc_(sequence_pooler::SequenceLearningCalculator::Config{
            num_columns_,
            cfg_.cells_per_column,
            cfg_.max_segments_per_cell,
            cfg_.max_synapses_per_segment,
            cfg_.connect_permanence,
            cfg_.seq_perm_inc,
            cfg_.seq_perm_dec,
        }),
        temporal_pool_calc_(temporal_pooler::TemporalPoolerCalculator::Config{
            num_columns_,
            cfg_.cells_per_column,
            cfg_.max_segments_per_cell,
            cfg_.max_synapses_per_segment,
            num_pot_syn_,
            cfg_.temp_spatial_perm_inc,
            cfg_.temp_active_predict_proximal_scale,
            cfg_.temp_prev_predict_proximal_scale,
            cfg_.temp_seq_perm_inc,
            cfg_.temp_seq_perm_dec,
            cfg_.min_num_syn_threshold,
            cfg_.new_syn_permanence,
            cfg_.connect_permanence,
        }),
        current_input_(std::make_shared<std::vector<int>>(
            static_cast<std::size_t>(cfg_.input_rows * cfg_.input_cols), 0)),
        rng_(cfg_.rng_seed) {
    col_syn_perm_.assign(static_cast<std::size_t>(num_columns_ * num_pot_syn_), 0.0f);
    std::uniform_real_distribution<float> up(0.0f, 1.0f);
    for (auto& p : col_syn_perm_) {
      p = up(rng_);
    }

    const std::size_t distal_count = static_cast<std::size_t>(num_columns_) *
                                     static_cast<std::size_t>(cfg_.cells_per_column) *
                                     static_cast<std::size_t>(cfg_.max_segments_per_cell) *
                                     static_cast<std::size_t>(cfg_.max_synapses_per_segment);
    distal_synapses_.assign(distal_count, sequence_pooler::DistalSynapse{0, 0, 0.0f});

    std::uniform_int_distribution<int> col_dis(0, num_columns_ - 1);
    std::uniform_int_distribution<int> cell_dis(0, cfg_.cells_per_column - 1);
    for (std::size_t i = 0; i < distal_count; ++i) {
      distal_synapses_[i] = sequence_pooler::DistalSynapse{col_dis(rng_), cell_dis(rng_), up(rng_)};
    }

    col_active01_.assign(static_cast<std::size_t>(num_columns_), 0);
    prev_active_col_indices_.clear();

    col_syn_perm_shape_ = {num_columns_, num_pot_syn_};
    input_shape_ = {cfg_.input_rows, cfg_.input_cols};
    col_grid_shape_ = {cfg_.col_rows, cfg_.col_cols};
  }

  void step(int time_step, const std::vector<int>& input_grid01) {
    notify_before_step();
    timestep_ = time_step;
    current_input_ = std::make_shared<std::vector<int>>(input_grid01);
    overlap_calc_.calculate_overlap(col_syn_perm_, col_syn_perm_shape_, input_grid01, input_shape_);
    const std::vector<float> col_overlap_scores = overlap_calc_.get_col_overlaps();

    inhibition_calc_.calculate_inhibition(col_overlap_scores, col_grid_shape_,
                                          overlap_calc_.get_col_pot_overlaps(), col_grid_shape_);
    const std::vector<int>& active_col_indices = inhibition_calc_.get_active_column_indices();
    for (int c : prev_active_col_indices_) {
      col_active01_[static_cast<std::size_t>(c)] = 0;
    }
    for (int c : active_col_indices) {
      col_active01_[static_cast<std::size_t>(c)] = 1;
    }
    prev_active_col_indices_ = active_col_indices;

    spatial_learn_calc_.calculate_spatiallearn_1d_active_indices(col_syn_perm_,
                                                                 col_syn_perm_shape_,
                                                                 overlap_calc_.get_col_pot_inputs(),
                                                                 overlap_calc_.get_col_pot_inputs_shape(),
                                                                 active_col_indices);

    active_cells_calc_.calculate_active_cells(time_step,
                                              active_col_indices,
                                              predict_cells_calc_.get_predict_cells_time(),
                                              predict_cells_calc_.get_active_segs_time(),
                                              distal_synapses_);

    predict_cells_calc_.calculate_predict_cells(time_step, active_cells_calc_.get_active_cells_time(), distal_synapses_);

    seq_learn_calc_.calculate_sequence_learning(time_step,
                                                active_cells_calc_.get_active_cells_time(),
                                                active_cells_calc_.get_learn_cells_time(),
                                                predict_cells_calc_.get_prev_active_segment_syn_bits(),
                                                predict_cells_calc_.get_current_best_segments(),
                                                predict_cells_calc_.get_current_active_segment_syn_bits(),
                                                predict_cells_calc_.synapse_words_per_segment(),
                                                distal_synapses_,
                                                active_cells_calc_.get_seg_ind_update_active(),
                                                active_cells_calc_.get_seg_active_syn_active(),
                                                active_cells_calc_.get_seg_ind_new_syn_active(),
                                                active_cells_calc_.get_seg_new_syn_active(),
                                                predict_cells_calc_.get_seg_ind_update_mutable(),
                                                predict_cells_calc_.get_seg_active_syn_mutable());

    temporal_pool_calc_.update_distal(time_step,
                                      active_cells_calc_.get_current_learn_cells_list(),
                                      active_cells_calc_.get_learn_cells_time(),
                                      predict_cells_calc_.get_predict_cells_time(),
                                      active_cells_calc_.get_active_cells_time(),
                                      predict_cells_calc_.get_active_segs_time(),
                                      active_cells_calc_.get_burst_cols_time(),
                                      distal_synapses_,
                                      active_cells_calc_.get_learn_segs_time());
    temporal_pool_calc_.update_proximal(time_step,
                                        overlap_calc_.get_col_pot_inputs(),
                                        col_syn_perm_,
                                        &col_active01_,
                                        &predict_cells_calc_.get_predict_cells_time());
    notify_after_step();
  }

  std::vector<int> activeColumnsInt01() {
    const std::vector<int> active_cols = inhibition_calc_.get_active_columns();
    std::vector<int> out(active_cols.size(), 0);
    for (std::size_t i = 0; i < active_cols.size(); ++i) {
      out[i] = (active_cols[i] != 0) ? 1 : 0;
    }
    return out;
  }

  // 0/1 per column: did the column win inhibition on the last step.
  // Non-const because InhibitionCalculator::get_active_columns() is non-const.
  std::vector<uint8_t> activeColumns01() {
    const std::vector<int> active_cols = inhibition_calc_.get_active_columns();
    std::vector<uint8_t> out(active_cols.size(), 0);
    for (std::size_t i = 0; i < active_cols.size(); ++i) {
      out[i] = (active_cols[i] != 0) ? 1 : 0;
    }
    return out;
  }

  // Last two timesteps each column burst. Shape (num_columns, 2). Set by
  // ActiveCellsCalculator for both new bursts and continuing bursts.
  const std::vector<int>& burst_columns_time() const {
    return active_cells_calc_.get_burst_cols_time();
  }

  std::vector<uint8_t> learnCells01(int time_step) const {
    const std::vector<int>& lc = active_cells_calc_.get_learn_cells_time();
    std::vector<uint8_t> out(static_cast<std::size_t>(num_columns_ * cfg_.cells_per_column), 0);
    for (int col = 0; col < num_columns_; ++col) {
      for (int cell = 0; cell < cfg_.cells_per_column; ++cell) {
        const int i0 = (col * cfg_.cells_per_column + cell) * 2 + 0;
        const int i1 = (col * cfg_.cells_per_column + cell) * 2 + 1;
        const bool learn =
            (lc[static_cast<std::size_t>(i0)] == time_step) || (lc[static_cast<std::size_t>(i1)] == time_step);
        out[static_cast<std::size_t>(col * cfg_.cells_per_column + cell)] = learn ? 1 : 0;
      }
    }
    return out;
  }

  std::mt19937& rng() { return rng_; }
  const Config& cfg() const { return cfg_; }
  htm_gui::Snapshot snapshot() const override {
    htm_gui::Snapshot s;
    s.timestep = timestep_;
    s.input_shape = {cfg_.input_rows, cfg_.input_cols};
    s.columns_shape = {cfg_.col_rows, cfg_.col_cols};
    s.cells_per_column = cfg_.cells_per_column;
    s.input = current_input_;
    s.active_column_indices = prev_active_col_indices_;
    s.column_cell_masks.resize(static_cast<std::size_t>(num_columns_));

    const auto& active = active_cells_calc_.get_active_cells_time();
    const auto& learning = active_cells_calc_.get_learn_cells_time();
    const auto& predictive = predict_cells_calc_.get_predict_cells_time();
    for (int col = 0; col < num_columns_; ++col) {
      htm_gui::ColumnCellMasks masks;
      for (int cell = 0; cell < cfg_.cells_per_column && cell < 64; ++cell) {
        const int base = (col * cfg_.cells_per_column + cell) * 2;
        const std::uint64_t bit = std::uint64_t{1} << cell;
        const auto set_at_time = [&](const std::vector<int>& values) {
          return values[static_cast<std::size_t>(base)] == timestep_ ||
                 values[static_cast<std::size_t>(base + 1)] == timestep_;
        };
        if (set_at_time(active)) masks.active |= bit;
        if (set_at_time(predictive)) masks.predictive |= bit;
        if (set_at_time(learning)) masks.learning |= bit;
      }
      s.column_cell_masks[static_cast<std::size_t>(col)] = masks;
    }
    return s;
  }

  void step(int /*n*/ = 1) override {}

  htm_gui::ProximalSynapseQuery query_proximal(int column_x, int column_y) const override {
    htm_gui::ProximalSynapseQuery q;
    q.column_x = column_x;
    q.column_y = column_y;
    if (column_x < 0 || column_x >= cfg_.col_cols ||
        column_y < 0 || column_y >= cfg_.col_rows) {
      return q;
    }

    const int col = column_x + column_y * cfg_.col_cols;
    const auto& overlaps = overlap_calc_.get_col_overlaps();
    const auto& potential_overlaps = overlap_calc_.get_col_pot_overlaps();
    q.overlap = overlaps[static_cast<std::size_t>(col)];
    q.potential_overlap = potential_overlaps[static_cast<std::size_t>(col)];

    const auto steps = overlap_utils::get_step_sizes(
        cfg_.input_cols, cfg_.input_rows, cfg_.col_cols, cfg_.col_rows,
        cfg_.pot_w, cfg_.pot_h);
    const int row_offset = cfg_.center_pot_synapses ? cfg_.pot_h / 2 : 0;
    const int col_offset = cfg_.center_pot_synapses ? cfg_.pot_w / 2 : 0;
    q.synapses.reserve(static_cast<std::size_t>(num_pot_syn_));
    for (int row = 0; row < cfg_.pot_h; ++row) {
      for (int column = 0; column < cfg_.pot_w; ++column) {
        int input_y = column_y * steps.second + row - row_offset;
        int input_x = column_x * steps.first + column - col_offset;
        if (cfg_.wrap_input) {
          input_y = (input_y % cfg_.input_rows + cfg_.input_rows) % cfg_.input_rows;
          input_x = (input_x % cfg_.input_cols + cfg_.input_cols) % cfg_.input_cols;
        }

        const int synapse = row * cfg_.pot_w + column;
        const float permanence =
            col_syn_perm_[static_cast<std::size_t>(col * num_pot_syn_ + synapse)];
        htm_gui::ProximalSynapseInfo info;
        info.input_x = input_x;
        info.input_y = input_y;
        if (input_x >= 0 && input_x < cfg_.input_cols &&
            input_y >= 0 && input_y < cfg_.input_rows) {
          info.input_value = (*current_input_)[static_cast<std::size_t>(
              input_y * cfg_.input_cols + input_x)];
        } else {
          info.input_x = -1;
          info.input_y = -1;
        }
        info.permanence = permanence;
        info.connected = permanence > cfg_.connected_perm;
        q.synapses.push_back(info);
      }
    }
    return q;
  }

  int num_segments(int /*column_x*/, int /*column_y*/, int /*cell*/) const override {
    return cfg_.max_segments_per_cell;
  }

  htm_gui::DistalSynapseQuery query_distal(
      int column_x, int column_y, int cell, int segment) const override {
    htm_gui::DistalSynapseQuery q;
    q.src_column_x = column_x;
    q.src_column_y = column_y;
    q.src_cell = cell;
    q.segment = segment;
    if (column_x < 0 || column_x >= cfg_.col_cols ||
        column_y < 0 || column_y >= cfg_.col_rows ||
        cell < 0 || cell >= cfg_.cells_per_column ||
        segment < 0 || segment >= cfg_.max_segments_per_cell) {
      return q;
    }

    const int col = column_x + column_y * cfg_.col_cols;
    q.last_sequence_learning_update =
        seq_learn_calc_.last_positive_update_time(col, cell, segment);
    q.last_temporal_pooling_update =
        temporal_pool_calc_.last_distal_update_time(col, cell, segment);
    q.synapses.reserve(static_cast<std::size_t>(cfg_.max_synapses_per_segment));
    for (int synapse = 0; synapse < cfg_.max_synapses_per_segment; ++synapse) {
      const std::size_t index = sequence_pooler::idx_distal_synapse(
          static_cast<std::size_t>(col), static_cast<std::size_t>(cell),
          static_cast<std::size_t>(segment), static_cast<std::size_t>(synapse),
          static_cast<std::size_t>(cfg_.cells_per_column),
          static_cast<std::size_t>(cfg_.max_segments_per_cell),
          static_cast<std::size_t>(cfg_.max_synapses_per_segment));
      const auto& distal = distal_synapses_[index];
      q.synapses.push_back({
          distal.target_col % cfg_.col_cols,
          distal.target_col / cfg_.col_cols,
          distal.target_cell,
          distal.perm,
          distal.perm > cfg_.connect_permanence,
      });
    }
    return q;
  }

  int activation_threshold() const override { return cfg_.activation_threshold; }
  std::string name() const override { return "HtmPipelineHarness"; }
  int timestep() const override { return timestep_; }

private:
  Config cfg_;
  int num_columns_;
  int num_pot_syn_;

  overlap::OverlapCalculator overlap_calc_;
  inhibition::InhibitionCalculator inhibition_calc_;
  spatiallearn::SpatialLearnCalculator spatial_learn_calc_;
  sequence_pooler::ActiveCellsCalculator active_cells_calc_;
  sequence_pooler::PredictCellsCalculator predict_cells_calc_;
  sequence_pooler::SequenceLearningCalculator seq_learn_calc_;
  temporal_pooler::TemporalPoolerCalculator temporal_pool_calc_;

  std::vector<float> col_syn_perm_;
  std::pair<int, int> col_syn_perm_shape_;
  std::pair<int, int> input_shape_;
  std::pair<int, int> col_grid_shape_;
  std::vector<sequence_pooler::DistalSynapse> distal_synapses_;

  std::vector<uint8_t> col_active01_;
  std::vector<int> prev_active_col_indices_;
  std::shared_ptr<std::vector<int>> current_input_;
  int timestep_{0};
  std::mt19937 rng_;
};

class TwoLayerHtmHarness : public htm_gui::IHtmRuntime, public htm_flow::StepObservable {
public:
  struct Config {
    HtmPipelineHarness::Config l0{};
    HtmPipelineHarness::Config l1{};
    std::uint32_t rng_seed = 123u;
  };

  explicit TwoLayerHtmHarness(Config cfg)
      : cfg_(cfg),
        rng_(cfg_.rng_seed),
        l0_(withSeed(cfg_.l0, cfg_.rng_seed)),
        l1_(withSeed(cfg_.l1, cfg_.rng_seed + 1u)) {
    EXPECT_EQ(l1_.cfg().input_rows, l0_.cfg().col_rows);
    EXPECT_EQ(l1_.cfg().input_cols, l0_.cfg().col_cols);
  }

  void step(int time_step, const std::vector<int>& input0) {
    notify_before_step();
    l0_.step(time_step, input0);
    const std::vector<int> l0_out = l0_.activeColumnsInt01();
    l1_.step(time_step, l0_out);
    notify_after_step();
  }

  HtmPipelineHarness& layer0() { return l0_; }
  HtmPipelineHarness& layer1() { return l1_; }
  const HtmPipelineHarness& layer0() const { return l0_; }
  const HtmPipelineHarness& layer1() const { return l1_; }

  std::mt19937& rng() { return rng_; }

  htm_gui::Snapshot snapshot() const override { return activeLayer().snapshot(); }
  void step(int /*n*/ = 1) override {}
  htm_gui::ProximalSynapseQuery query_proximal(int x, int y) const override {
    return activeLayer().query_proximal(x, y);
  }
  int num_segments(int x, int y, int cell) const override {
    return activeLayer().num_segments(x, y, cell);
  }
  htm_gui::DistalSynapseQuery query_distal(
      int x, int y, int cell, int segment) const override {
    return activeLayer().query_distal(x, y, cell, segment);
  }
  std::vector<htm_gui::InputSequence> layer_options() const override {
    return {{0, "Layer 0"}, {1, "Layer 1"}};
  }
  int num_layers() const override { return 2; }
  int active_layer() const override { return active_layer_; }
  void set_active_layer(int index) override {
    if (index == 0 || index == 1) active_layer_ = index;
  }
  int activation_threshold() const override {
    return activeLayer().activation_threshold();
  }
  std::string name() const override { return "TwoLayerHtmHarness"; }
  int timestep() const override { return activeLayer().timestep(); }

private:
  static HtmPipelineHarness::Config withSeed(HtmPipelineHarness::Config c, std::uint32_t seed) {
    c.rng_seed = seed;
    return c;
  }

  Config cfg_;
  std::mt19937 rng_;
  HtmPipelineHarness l0_;
  HtmPipelineHarness l1_;
  int active_layer_{0};

  const HtmPipelineHarness& activeLayer() const {
    return active_layer_ == 0 ? l0_ : l1_;
  }
};

// Run N steps with an injected step function and input generator.
template <typename StepFn, typename InputFn>
inline void runSteps(int start_time_step, int num_steps, StepFn&& step_fn, InputFn&& next_input) {
  for (int dt = 0; dt < num_steps; ++dt) {
    const int t = start_time_step + dt;
    step_fn(t, next_input());
  }
}

} // namespace temporal_pooling_test_utils

