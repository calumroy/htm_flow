#include <gtest/gtest.h>
#include <htm_flow/htm_layer.hpp>

#include "../test_utils/tp_metrics.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

htm_flow::HTMLayerConfig replayConfig(bool enabled) {
  htm_flow::HTMLayerConfig cfg;
  cfg.random_seed = 123u;
  cfg.num_input_rows = cfg.pot_height = 8;
  cfg.num_input_cols = cfg.pot_width = 8;
  cfg.num_column_rows = 8;
  cfg.num_column_cols = cfg.inhibition_width = 12;
  cfg.strict_local_activity = true;
  cfg.max_segments_per_cell = 4;
  cfg.max_synapses_per_segment = 10;
  cfg.activation_threshold = cfg.min_num_syn_threshold = 3;
  cfg.spatial_permanence_dec = cfg.sequence_permanence_dec = 0.02f;
  cfg.active_col_permanence_dec = 0.01f;
  cfg.temp_enabled = enabled;
  cfg.temp_spatial_permanence_inc = 0.12f;
  cfg.temp_prev_predict_proximal_scale = 0.5f;
  cfg.temp_sequence_permanence_inc = 0.21f;
  cfg.temp_sequence_permanence_dec = 0.002f;
  return cfg;
}

struct Replay {
  std::vector<uint8_t> pooled;
  double retention = 0;
  double transition_bursts = 0;
};

// Each position is a different vertical line. Blank steps separate sequences
// and do not count towards either retention or bursting.
Replay play(htm_flow::HTMLayer& layer, int first) {
  std::vector<int> input(64);
  layer.set_input(input);
  layer.step(4);
  Replay result;
  result.pooled.resize(layer.num_columns());
  temporal_pooling_test_utils::TemporalPoolingMeasure measure;
  for (int x = first; x < first + 4; ++x) {
    std::fill(input.begin(), input.end(), 0);
    for (int y = 0; y < 8; ++y) {
      input[y * 8 + x] = 1;
    }
    layer.set_input(input);
    layer.step();
    std::vector<uint8_t> winners(layer.num_columns());
    EXPECT_FALSE(layer.active_column_indices().empty()) << "line " << x;
    for (int col : layer.active_column_indices()) {
      winners[col] = 1;
      ++result.pooled[col];
    }
    result.retention = measure.temporalPoolingPercent(winners);
    // The first line has no predecessor. Count any burst that continues
    // into the next three positions, even if the same column keeps winning.
    if (x != first) {
      result.transition_bursts += temporal_pooling_test_utils::burstFraction(
          winners, layer.burst_columns_time(), layer.timestep()) / 3;
    }
  }
  for (auto& count : result.pooled) {
    count = count >= 2;
  }
  return result;
}

TEST(TemporalPoolingReplay, RetainsMoreWinnersThanTheSameLayerWithPoolingOff) {
  /*
  With temporal pooling on, more columns should win again as the line moves.

  Steps:
  1. Train two identical layers for 40 cycles at x positions 0, 1, 2 and 3.
     Enable temporal pooling in only one layer.
  2. Replay the sequence once in each layer.
  3. Compare how often winners win again. Check bursting with pooling on.

  Pass: Pooling raises winner retention by at least 25 percentage points.
  With pooling on, at most 10% of winners burst on average across the moves.
  */

  htm_flow::HTMLayer off(replayConfig(false));
  htm_flow::HTMLayer on(replayConfig(true));
  for (int i = 0; i < 40; ++i) {
    play(off, 0);
    play(on, 0);
  }
  const auto baseline = play(off, 0);
  const auto pooled = play(on, 0);
  std::cout << "Retention off/on: " << baseline.retention << "/" << pooled.retention
            << " transition bursts off/on: " << baseline.transition_bursts << "/"
            << pooled.transition_bursts << '\n';
  EXPECT_GE(pooled.retention, baseline.retention + 0.25);
  EXPECT_LE(pooled.transition_bursts, 0.10);
}

TEST(TemporalPoolingReplay, RecallsPooledColumnsAfterAnUnrelatedSequence) {
  /*
  The layer should recall A's pooled columns after seeing an unrelated sequence B.
  A pooled column wins at two or more positions in one sequence.

  Steps:
  1. Train on A (x positions 0 to 3) then B (4 to 7) for 40 cycles.
     Separate sequences with four blank steps.
  2. Replay A, B and A again. Record pooled columns and bursts for each replay.
  3. Compare the two A records for recall and the first A with B for overlap.

  Pass: Recall is at least 75% and overlap between A and B is at most 25%.
  Each replay has pooled columns. At most 10% of winners burst on average
  across the moves in each replay.
  */

  htm_flow::HTMLayer layer(replayConfig(true));
  for (int i = 0; i < 40; ++i) {
    play(layer, 0);
    play(layer, 4);
  }
  const auto a = play(layer, 0);
  const auto b = play(layer, 4);
  const auto again = play(layer, 0);
  using temporal_pooling_test_utils::similarityPercent;
  const double recall = std::min(similarityPercent(a.pooled, again.pooled),
                                 similarityPercent(again.pooled, a.pooled));
  const double overlap = std::max(similarityPercent(a.pooled, b.pooled),
                                  similarityPercent(b.pooled, a.pooled));
  std::cout << "Recall: " << recall << " unrelated overlap: " << overlap
            << " transition bursts A/B/A: " << a.transition_bursts << "/"
            << b.transition_bursts << "/" << again.transition_bursts << '\n';
  for (const auto* replay : {&a, &b, &again}) {
    EXPECT_GT(std::count(replay->pooled.begin(), replay->pooled.end(), 1), 0);
    EXPECT_LE(replay->transition_bursts, 0.10);
  }
  EXPECT_GE(recall, 0.75);
  EXPECT_LE(overlap, 0.25);
}

} // namespace
