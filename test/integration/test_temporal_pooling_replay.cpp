#include <gtest/gtest.h>
#include <htm_flow/htm_layer.hpp>

#include "../test_utils/tp_metrics.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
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
  std::vector<std::uint64_t> cells;
  std::vector<uint8_t> positions;
  double retention = 0;
  double transition_bursts = 0;
};

// Each position is a different vertical line.
Replay play(htm_flow::HTMLayer& layer, int first, bool continuous = false) {
  std::vector<int> input(64);
  if (!continuous) {
    layer.set_input(input);
    layer.step(4);
  }
  Replay result;
  result.pooled.resize(layer.num_columns());
  result.cells.resize(layer.num_columns());
  result.positions.resize(layer.num_columns());
  temporal_pooling_test_utils::TemporalPoolingMeasure measure;
  for (int x = first; x < first + 4; ++x) {
    std::fill(input.begin(), input.end(), 0);
    for (int y = 0; y < 8; ++y) {
      input[y * 8 + x] = 1;
    }
    layer.set_input(input);
    layer.step();
    std::vector<uint8_t> winners(layer.num_columns());
    const auto snap = layer.snapshot();
    EXPECT_FALSE(layer.active_column_indices().empty()) << "line " << x;
    for (int col : layer.active_column_indices()) {
      winners[col] = 1;
      ++result.pooled[col];
      result.cells[col] |= snap.column_cell_masks[col].active;
      result.positions[col] |= 1u << (x - first);
    }
    result.retention = measure.temporalPoolingPercent(winners);
    // Only count transitions within this four-position window.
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

void checkContinuousWindows(unsigned seed, int cycles, bool shuffle) {
  using temporal_pooling_test_utils::similarityPercent;
  SCOPED_TRACE(testing::Message() << "seed=" << seed << " cycles=" << cycles << " shuffle=" << shuffle);
  auto cfg = replayConfig(true);
  cfg.use_learning_context = true;
  cfg.random_seed = seed;
  htm_flow::HTMLayer layer(cfg);
  std::mt19937 order(1234);
  for (int i = 0; i < cycles; ++i) {
    const int first = shuffle && order() % 2 ? 4 : 0;
    play(layer, first, true);
    play(layer, 4 - first, true);
  }
  const auto a = play(layer, 0, true);
  const auto b = play(layer, 4, true);
  const auto again = play(layer, 0, true);
  int shared = 0, same_cell = 0, across_edge = 0;
  for (int c = 0; c < layer.num_columns(); ++c) {
    if (!a.pooled[c] || !b.pooled[c]) continue;
    ++shared;
    same_cell += (a.cells[c] & b.cells[c]) != 0;
    across_edge += ((a.positions[c] & 8) && (b.positions[c] & 1)) ||
                   ((b.positions[c] & 8) && (again.positions[c] & 1));
  }
  const auto overlap = std::max(similarityPercent(a.pooled, b.pooled),
                                similarityPercent(b.pooled, a.pooled));
  const auto recall = std::min(similarityPercent(a.pooled, again.pooled),
                               similarityPercent(again.pooled, a.pooled));
  std::cout << "Seed=" << seed << " cycles=" << cycles << " shuffle=" << shuffle
            << " pooled A/B: " << std::count(a.pooled.begin(), a.pooled.end(), 1)
            << "/" << std::count(b.pooled.begin(), b.pooled.end(), 1)
            << " shared: " << shared << " same cell: " << same_cell
            << " across edge: " << across_edge << " overlap: " << overlap
            << " recall: " << recall << '\n';
  for (const auto* replay : {&a, &b, &again}) {
    EXPECT_GT(std::count(replay->pooled.begin(), replay->pooled.end(), 1), 0);
    EXPECT_GE(replay->retention, 0.25);
    EXPECT_LE(replay->transition_bursts, 0.10);
  }
  EXPECT_GE(recall, 0.75);
  EXPECT_LE(overlap, 0.25);
}

TEST(TemporalPoolingReplay, ContinuousWindowsStayDistinct) {
  // 1. Repeat positions 0 to 7 without gaps. Replay windows A, B and A.
  // 2. Count shared columns, shared cells and winners spanning a window edge.
  // Pass: recall >=75%, overlap <=25%, retention >=25% and bursts <=10%.
  checkContinuousWindows(123, 40, false);
}

TEST(TemporalPoolingReplay, ExtendedTrainingKeepsBothPoolsDistinct) {
  // 1. Train for 100 cycles in fixed and shuffled order without gaps.
  // 2. Replay A, B and A while learning continues.
  // Pass: recall >=75%, overlap <=25%, retention >=25% and bursts <=10%.
  for (bool shuffle : {false, true}) checkContinuousWindows(123, 100, shuffle);
}

TEST(TemporalPoolingReplay, DISABLED_WindowOrderDiagnosis) {
  // 1. Compare fixed and shuffled window order after 40 and 100 cycles.
  // 2. Keep learning during replay. Never signal a window boundary.
  // Pass: recall >=75%, overlap <=25%, retention >=25% and bursts <=10%.
  for (int cycles : {40, 100}) {
    for (bool shuffle : {false, true}) {
      for (unsigned seed = 123; seed <= 127; ++seed) {
        checkContinuousWindows(seed, cycles, shuffle);
      }
    }
  }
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
