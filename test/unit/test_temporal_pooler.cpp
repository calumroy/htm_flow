#include <gtest/gtest.h>

#include <set>

#include <htm_flow/sequence_pooler/predict_cells.hpp>
#include <htm_flow/temporal_pooler/temporal_pooler.hpp>

using temporal_pooler::TemporalPoolerCalculator;
using sequence_pooler::DistalSynapse;

namespace {

inline int idx_cell_time(int num_cells_per_col, int col, int cell, int slot) {
  return (col * num_cells_per_col + cell) * 2 + slot;
}

inline int idx_cell_seg(int num_cells_per_col, int max_segments_per_cell, int col, int cell, int seg) {
  return (col * num_cells_per_col + cell) * max_segments_per_cell + seg;
}

} // namespace

TEST(TemporalPooler, DisjointInputCreditRequiresPredictedWinAndStrongerPreviousInput) {
  // Each input has a different winner. The last winner can learn the
  // previous pattern only after two steps without a recent repeat.
  enum Case { Normal, Disabled, Burst, NoPrediction, Repeated, Equal, Gap, MissedProximal };
  for (Case scenario : {Normal, Disabled, Burst, NoPrediction, Repeated, Equal, Gap, MissedProximal}) {
    SCOPED_TRACE(scenario);
    TemporalPoolerCalculator::Config cfg;
    cfg.num_columns = 5;
    cfg.cells_per_column = cfg.max_segments_per_cell = 1;
    cfg.max_synapses_per_segment = cfg.num_pot_synapses = 3;
    cfg.unique_sequence_targets = cfg.use_repeat_context = true;
    cfg.learn_disjoint_inputs = scenario != Disabled;
    cfg.spatial_permanence_inc = 0.12f;
    cfg.seq_permanence_inc = 0.1f;
    cfg.new_syn_permanence = 0.3f;
    cfg.connect_permanence = 0.2f;
    TemporalPoolerCalculator pooler(cfg);
    std::vector<int> cells(10, -1), predictions(10, -1), bursts(10, -1), segments(5, -1);
    std::vector<DistalSynapse> distal(15);
    std::vector<float> perm(15, 0.0f);
    perm[9] = 0.5f;
    perm[10] = scenario == Equal ? 0.3f : 0.5f;
    perm[12] = 0.25f;
    for (int i = 0; i < 5; ++i) {
      const int t = i + 1 + (scenario == Gap && i == 4);
      const int col = scenario == Repeated && i == 2 ? 0 : i;
      cells[2 * col + t % 2] = t;
      if (i == 4 && scenario != NoPrediction) predictions[8] = t - 1;
      if (i == 4 && scenario == Burst) bursts[8] = t;
      pooler.update_distal(t, {{col, 0}}, cells, predictions, cells, segments, bursts, distal);
      if (i == 3 && scenario == MissedProximal) continue;
      std::vector<int> inputs(15);
      for (int c = 0; c < 5; ++c) {
        if (i == 3) inputs[3 * c] = inputs[3 * c + 1] = 1;
        else inputs[3 * c + 2] = 1;
      }
      const auto stats = pooler.update_proximal(t, inputs, perm, nullptr, nullptr, 0.3f);
      if (i == 4) {
        EXPECT_EQ(stats.newly_connected, scenario == Normal ? 1 : 0);
        EXPECT_FLOAT_EQ(perm[12], scenario == Normal ? 0.37f : 0.25f);
        EXPECT_FLOAT_EQ(perm[13], scenario == Normal ? 0.12f : 0.0f);
        EXPECT_FLOAT_EQ(perm[14], scenario == Burst || scenario == NoPrediction ? 0.0f : 0.03f);
      }
    }
  }
}

TEST(TemporalPooler, FirstSharedWinnerRequiresPredictedAndConnectedColumns) {
  // At t=4 the winners connect to 8 of 12 active inputs. This is
  // below the usual gate of >9. At t=5 two of three winners see all
  // three active bits. Check credit on the bit present only at t=4.
  enum Case { Normal, HalfConnected, EqualDensity, MissingPrediction, WeakWinners, Carry, Return };
  for (Case scenario : {Normal, HalfConnected, EqualDensity, MissingPrediction, WeakWinners, Carry, Return}) {
    SCOPED_TRACE(scenario);
    TemporalPoolerCalculator::Config cfg;
    cfg.num_columns = 9;
    cfg.cells_per_column = cfg.max_segments_per_cell = 1;
    cfg.max_synapses_per_segment = cfg.num_pot_synapses = 4;
    cfg.unique_sequence_targets = cfg.use_repeat_context = cfg.learn_disjoint_inputs = true;
    cfg.spatial_permanence_inc = 0.12f;
    cfg.seq_permanence_inc = 0.1f;
    cfg.new_syn_permanence = 0.3f;
    cfg.connect_permanence = 0.2f;
    TemporalPoolerCalculator tp(cfg);
    std::vector<int> cells(18, -1), predictions(18, -1), bursts(18, -1), segments(9, -1);
    std::vector<DistalSynapse> distal(36);
    std::vector<float> perm(36, 0.0f);
    for (int i = 0; i < (scenario == HalfConnected ? 6 : 8); ++i) perm[12 + i] = 0.5f;
    for (int col : {6, 7}) {
      for (int bit = 0; bit < 3; ++bit) perm[4 * col + bit] = 0.5f;
    }
    if (scenario == WeakWinners) perm[30] = 0.3f;
    for (int t = 1; t <= 5; ++t) {
      std::vector<std::pair<int, int>> group{{t - 1, 0}};
      if (t == 2 && scenario == Return) group = {{3, 0}};
      if (t == 4) group = {{3, 0}, {4, 0}, {5, 0}};
      if (t == 5) {
        group = {{6, 0}, {7, 0}, {scenario == Carry ? 5 : 8, 0}};
        for (auto cc : group) predictions[2 * cc.first] = 4;
        if (scenario == MissingPrediction) predictions[16] = -1;
      }
      for (auto cc : group) cells[2 * cc.first + t % 2] = t;
      tp.update_distal(t, group, cells, predictions, cells, segments, bursts, distal);
      std::vector<int> inputs(36, 1);
      if (t != 4) {
        for (int col = 0; col < 9; ++col) {
          if (scenario != EqualDensity || col >= 6) inputs[4 * col + 3] = 0;
        }
      }
      tp.update_proximal(t, inputs, perm, nullptr, nullptr, 0.3f);
    }
    EXPECT_FLOAT_EQ(perm[27], scenario == Normal ? 0.12f : 0.0f);
  }
}

TEST(TemporalPooler, SparseReturnAllowsLearningUntilMultipleWinnersCarryOver) {
  // Column 1 returns after a gap. One adjacent repeat can coexist
  // with that return, but two adjacent repeats close the exception.
  for (int carried : {0, 1, 2}) {
    SCOPED_TRACE(carried);
    TemporalPoolerCalculator::Config cfg;
    cfg.num_columns = 5;
    cfg.cells_per_column = cfg.max_segments_per_cell = 1;
    cfg.max_synapses_per_segment = cfg.num_pot_synapses = 3;
    cfg.unique_sequence_targets = cfg.use_repeat_context = cfg.learn_disjoint_inputs = true;
    cfg.spatial_permanence_inc = 0.12f;
    cfg.seq_permanence_inc = 0.1f;
    cfg.new_syn_permanence = 0.3f;
    cfg.connect_permanence = 0.2f;
    TemporalPoolerCalculator tp(cfg);
    std::vector<int> cells(10, -1), predictions(10, -1), bursts(10, -1), segments(5, -1);
    std::vector<DistalSynapse> distal(15);
    std::vector<float> perm(15, 0.0f);
    perm[3] = perm[4] = perm[9] = perm[10] = 0.5f;
    for (int t = 1; t <= 5; ++t) {
      std::vector<std::pair<int, int>> group{{t - 1, 0}};
      if (t == 4 || (t == 5 && carried == 2)) group.emplace_back(1, 0);
      if (t == 5 && carried > 0) group.emplace_back(3, 0);
      for (auto cc : group) cells[2 * cc.first + t % 2] = t;
      if (t == 5) predictions[8] = 4;
      tp.update_distal(t, group, cells, predictions, cells, segments, bursts, distal);
      std::vector<int> inputs(15);
      for (int c = 0; c < 5; ++c) {
        if (t == 4) inputs[3 * c] = inputs[3 * c + 1] = 1;
        else inputs[3 * c + 2] = 1;
      }
      tp.update_proximal(t, inputs, perm, nullptr, nullptr, 0.3f);
    }
    EXPECT_FLOAT_EQ(perm[12], carried < 2 ? 0.12f : 0.0f);
    EXPECT_FLOAT_EQ(perm[13], carried < 2 ? 0.12f : 0.0f);
  }
}

TEST(TemporalPooler, FirstContinuationLearnsOnlyFromConfirmedTransition) {
  // A cue precedes an intervening input, a predicted win and a carried cell.
  // Replay the cue alone and check which segment actually fires.
  enum Case { Normal, Disabled, MissedOnset, Unconfirmed, BurstOnset, BurstNow,
              ChangedCell, Continued, SparseCue, Claimed };
  for (Case scenario : {Normal, Disabled, MissedOnset, Unconfirmed, BurstOnset,
                        BurstNow, ChangedCell, Continued, SparseCue, Claimed}) {
    SCOPED_TRACE(scenario);
    TemporalPoolerCalculator::Config cfg;
    cfg.num_columns = 9;
    cfg.cells_per_column = cfg.max_segments_per_cell = 2;
    cfg.num_pot_synapses = 1;
    cfg.max_synapses_per_segment = 3;
    cfg.min_num_syn_threshold = 2;
    cfg.spatial_permanence_inc = cfg.seq_permanence_inc = 0.1f;
    cfg.new_syn_permanence = 0.3f;
    cfg.connect_permanence = 0.2f;
    cfg.unique_sequence_targets = cfg.use_repeat_context = true;
    cfg.learn_disjoint_inputs = scenario != Disabled;
    TemporalPoolerCalculator tp(cfg);
    std::vector<DistalSynapse> distal(108);
    std::vector<int> cells(36, -1), predictions(36, -1), bursts(18, -1);
    std::vector<int> active(36, -1), claimed(36, -1);
    const auto step = [&](int t, std::vector<std::pair<int, int>> group) {
      for (auto [col, cell] : group) cells[idx_cell_time(2, col, cell, t % 2)] = t;
      tp.update_distal(t, group, cells, predictions, cells, active, bursts, distal, claimed);
    };
    if (scenario == SparseCue) step(1, {{0, 0}, {1, 0}});
    else step(1, {{0, 0}, {1, 0}, {2, 0}});
    step(2, {{scenario == Continued ? 4 : 3, 0}});
    if (scenario != MissedOnset) predictions[idx_cell_time(2, 4, 0, 0)] = 2;
    if (scenario == BurstOnset) bursts[8] = 3;
    step(3, {{4, 0}, {5, 0}, {6, 0}});
    if (scenario != Unconfirmed) predictions[idx_cell_time(2, 7, 0, 0)] = 3;
    if (scenario == BurstNow) bursts[8] = 4;
    const int first = idx_cell_seg(2, 2, 4, 0, 0);
    if (scenario == Claimed) claimed[first] = claimed[first + 1] = 3;
    step(4, {{4, scenario == ChangedCell ? 1 : 0}, {7, 0}});

    // A continuation without a fresh prediction earns no proximal credit.
    std::vector<float> perm(9, 0.0f);
    tp.update_proximal(4, std::vector<int>(9, 1), perm);
    EXPECT_FLOAT_EQ(perm[4], 0.0f);
    EXPECT_EQ(perm[7] > 0.0f, scenario != Unconfirmed);
    sequence_pooler::PredictCellsCalculator predictor({9, 2, 2, 3, 0.2f, 2});
    std::vector<int> replay(36, -1);
    for (int col : {0, 1, 2}) replay[idx_cell_time(2, col, 0, 0)] = 5;
    predictor.calculate_predict_cells(5, replay, distal);
    const auto& fired = predictor.get_active_segs_time();
    EXPECT_EQ(std::find(fired.begin() + first, fired.begin() + first + 4, 5)
                  != fired.begin() + first + 4, scenario == Normal);
  }
}

TEST(TemporalPooler, ConfirmedContinuationMaintainsOnlyEstablishedInputs) {
  // The same cell wins twice, with a prediction only for the first win.
  // A second predicted column confirms the transition. Only the two
  // connected bits of the earlier pattern can earn maintenance credit.
  enum Case { Normal, Disabled, Unconfirmed, Burst, Weak, EqualDensity, MissingInput, Overlap };
  for (Case scenario : {Normal, Disabled, Unconfirmed, Burst, Weak, EqualDensity, MissingInput, Overlap}) {
    SCOPED_TRACE(scenario);
    TemporalPoolerCalculator::Config cfg;
    cfg.num_columns = 5;
    cfg.cells_per_column = cfg.max_segments_per_cell = cfg.max_synapses_per_segment = 1;
    cfg.num_pot_synapses = 4;
    cfg.min_num_syn_threshold = 0;
    cfg.unique_sequence_targets = cfg.use_repeat_context = true;
    cfg.learn_disjoint_inputs = scenario != Disabled;
    cfg.spatial_permanence_inc = 0.12f;
    cfg.seq_permanence_inc = 0.1f;
    cfg.new_syn_permanence = 0.3f;
    cfg.connect_permanence = 0.2f;
    TemporalPoolerCalculator tp(cfg);
    std::vector<int> cells(10, -1), predictions(10, -1), bursts(10, -1), segments(5, -1);
    std::vector<DistalSynapse> distal(5);
    std::vector<float> perm(20, 0.0f);
    for (int t = 1; t <= 4; ++t) {
      std::vector<std::pair<int, int>> group{{t - 1, 0}};
      if (t == 2 && scenario == Overlap) group.emplace_back(3, 0);
      if (t == 3) predictions[4] = 2;
      if (t == 4) {
        group.emplace_back(2, 0);
        if (scenario != Unconfirmed) predictions[6] = 3;
        if (scenario == Burst) bursts[4] = 4;
      }
      for (auto cc : group) cells[2 * cc.first + t % 2] = t;
      tp.update_distal(t, group, cells, predictions, cells, segments, bursts, distal);
      if (scenario == MissingInput && t == 3) continue;
      std::vector<int> inputs(20, 0);
      if (t == 3) inputs[8] = inputs[9] = inputs[10] = 1;
      if (t == 4) {
        inputs[11] = 1;
        if (scenario == EqualDensity) inputs[8] = inputs[9] = 1;
        perm[8] = 0.5f;
        perm[9] = scenario == Weak ? 0.3f : 0.5f;
        perm[10] = 0.3f;
      }
      tp.update_proximal(t, inputs, perm, nullptr, nullptr, 0.3f);
    }
    EXPECT_FLOAT_EQ(perm[8], scenario == Normal ? 0.62f : 0.5f);
    EXPECT_FLOAT_EQ(perm[10], 0.3f);
    EXPECT_FLOAT_EQ(perm[11], 0.0f);
  }
}

TEST(TemporalPooler, LimitGrowthOnlyWhenSeveralRetainedColumnsPartiallyMatch) {
  // First confirm a pair on columns 2 and 3. Later, both are predicted
  // for a new ending after a near-match. Column 6 already spans the pair.
  enum Case { Both, Single, NoRepeat, NoConfirmation, Gap };
  for (Case scenario : {Both, Single, NoRepeat, NoConfirmation, Gap}) {
    SCOPED_TRACE(scenario);
    TemporalPoolerCalculator::Config cfg;
    cfg.num_columns = 8;
    cfg.cells_per_column = cfg.max_segments_per_cell = cfg.max_synapses_per_segment = 1;
    cfg.num_pot_synapses = 4;
    cfg.min_num_syn_threshold = 0;
    cfg.unique_sequence_targets = cfg.use_repeat_context = cfg.learn_disjoint_inputs = true;
    cfg.spatial_permanence_inc = 0.12f;
    cfg.seq_permanence_inc = 0.1f;
    cfg.new_syn_permanence = 0.3f;
    cfg.connect_permanence = 0.2f;
    TemporalPoolerCalculator tp(cfg);
    std::vector<int> cells(16, -1), predictions(16, -1), bursts(16, -1), segments(8, -1);
    std::vector<DistalSynapse> distal(8);
    std::vector<float> perm(32, 0.5f);
    const auto step = [&](int t, std::vector<std::pair<int, int>> group, bool dense = false) {
      for (auto cc : group) cells[2 * cc.first + t % 2] = t;
      tp.update_distal(t, group, cells, predictions, cells, segments, bursts, distal);
      std::vector<int> inputs(32);
      for (int c = 0; c < 8; ++c) {
        if (dense) inputs[4 * c] = inputs[4 * c + 1] = inputs[4 * c + 2] = 1;
        else inputs[4 * c + 3] = 1;
      }
      tp.update_proximal(t, inputs, perm, nullptr, nullptr, 0.3f);
    };
    step(1, {{0, 0}});
    step(2, {{1, 0}});
    predictions[4] = predictions[6] = 2;
    step(3, {{2, 0}, {3, 0}}, true);
    if (scenario != NoConfirmation) predictions[8] = 3;
    step(4, {{2, 0}, {3, 0}, {4, 0}});
    const int t = scenario == Gap ? 6 : 5;
    step(t, {{0, 0}});
    step(t + 1, {{1, 0}});
    step(t + 2, {{5, 0}});
    step(t + 3, {{6, 0}}, true);
    perm[10] = perm[14] = perm[30] = 0.3f;
    predictions[4] = predictions[14] = t + 3;
    if (scenario != Single) predictions[6] = t + 3;
    std::vector<std::pair<int, int>> winners{{2, 0}, {3, 0}, {7, 0}};
    if (scenario != NoRepeat) winners.emplace_back(6, 0);
    const float strong = perm[8];
    step(t + 4, winners);
    EXPECT_FLOAT_EQ(perm[8], strong + 0.12f);
    EXPECT_FLOAT_EQ(perm[10], scenario == Both ? 0.3f : 0.42f);
    EXPECT_FLOAT_EQ(perm[30], 0.42f);  // A new column can still learn.
  }
}

TEST(TemporalPooler, ConsecutiveWinKeepsCueThroughUnrelatedWriteBeforeReplay) {
  // Column 2 wins twice and learns cue 0. Before that cue returns,
  // another predicted win learns cue 3. Slot 2 belongs to sequence memory.
  TemporalPoolerCalculator::Config cfg;
  cfg.num_columns = 5;
  cfg.cells_per_column = cfg.num_pot_synapses = cfg.max_synapses_per_segment = 1;
  cfg.max_segments_per_cell = 3;
  cfg.min_num_syn_threshold = 0;
  cfg.seq_permanence_inc = 0.1f;
  cfg.new_syn_permanence = 0.3f;
  cfg.connect_permanence = 0.2f;
  cfg.unique_sequence_targets = cfg.use_repeat_context = cfg.learn_disjoint_inputs = true;
  TemporalPoolerCalculator tp(cfg);
  std::vector<DistalSynapse> distal(15);
  std::vector<int> cells(10, -1), predictions(10, -1), bursts(10, -1);
  std::vector<int> active(15, -1), claimed(15, -1);
  const int first = idx_cell_seg(1, 3, 2, 0, 0);
  claimed[first + 2] = 1;
  const auto step = [&](int t, std::vector<std::pair<int, int>> group) {
    for (auto cc : group) cells[2 * cc.first + t % 2] = t;
    tp.update_distal(t, group, cells, predictions, cells, active, bursts, distal, claimed);
  };
  step(1, {{0, 0}});
  step(2, {{1, 0}});
  step(3, {{2, 0}});
  predictions[4] = 3;
  step(4, {{2, 0}});
  step(5, {{3, 0}});
  step(6, {{4, 0}});
  predictions[4] = 6;
  step(7, {{2, 0}, {4, 0}});
  EXPECT_EQ(distal[first].target_col, 3);
  EXPECT_FLOAT_EQ(distal[first].perm, 0.3f);
  EXPECT_FLOAT_EQ(distal[first + 2].perm, 0.0f);
  sequence_pooler::PredictCellsCalculator predictor({5, 1, 3, 1, 0.2f, 0});
  std::vector<int> replay(10, -1);
  replay[0] = 8;
  predictor.calculate_predict_cells(8, replay, distal);
  EXPECT_EQ(predictor.get_active_segs_time()[first + 1], 8);
}

TEST(TemporalPooler, InterleavedReturnNeedsAnEarlierRepeatAndNoNearerMatch) {
  // Replay the initial context after X A B A C B. Remove the second A,
  // or let another column carry over from C. Neither should learn X.
  for (int variant : {0, 1, 2}) {
    SCOPED_TRACE(variant);
    TemporalPoolerCalculator::Config cfg;
    cfg.num_columns = 7;
    cfg.cells_per_column = cfg.num_pot_synapses = cfg.max_segments_per_cell = 1;
    cfg.max_synapses_per_segment = 3;
    cfg.seq_permanence_inc = 0.1f;
    cfg.new_syn_permanence = 0.3f;
    cfg.connect_permanence = 0.2f;
    cfg.unique_sequence_targets = cfg.use_repeat_context = true;
    TemporalPoolerCalculator pooler(cfg);
    sequence_pooler::PredictCellsCalculator predictor({7, 1, 1, 3, cfg.connect_permanence, 2});
    std::vector<DistalSynapse> distal(21);
    std::vector<int> cells(14, -1), predictions(14, -1), bursts(14, -1), active(7, -1);
    const auto step = [&](int t, std::vector<std::pair<int, int>> group) {
      for (auto cc : group) cells[2 * cc.first + t % 2] = t;
      pooler.update_distal(t, group, cells, predictions, cells, active, bursts, distal);
    };
    step(1, {{0, 0}, {1, 0}, {2, 0}});
    step(2, {{3, 0}});
    step(3, {{4, 0}});
    step(4, {{variant == 1 ? 6 : 3, 0}});
    step(5, {{5, 0}});
    predictions[8] = 5;
    step(6, {{4, 0}, {variant == 2 ? 5 : 6, 0}});
    for (int c = 0; c < 3; ++c) cells[2 * c] = 7;
    predictor.calculate_predict_cells(7, cells, distal);
    EXPECT_EQ(predictor.get_active_segs_time()[4] == 7, variant == 0);
  }
}

TEST(TemporalPooler, RepeatContextUsesOneEarlierGroupPerSegment) {
  // Groups A, B, C and D are disjoint. At t=5 a column from C and a
  // column from D win again, alongside a new winner. Check real firing
  // on replay of each group, including an unrelated control.
  TemporalPoolerCalculator::Config cfg;
  cfg.num_columns = 13;
  cfg.cells_per_column = cfg.num_pot_synapses = cfg.max_segments_per_cell = 1;
  cfg.max_synapses_per_segment = 3;
  cfg.seq_permanence_inc = 0.1f;
  cfg.new_syn_permanence = 0.3f;
  cfg.connect_permanence = 0.2f;
  cfg.use_repeat_context = true;
  cfg.unique_sequence_targets = true;
  TemporalPoolerCalculator pooler(cfg);
  sequence_pooler::PredictCellsCalculator predictor({13, 1, 1, 3, cfg.connect_permanence, 2});
  std::vector<DistalSynapse> distal(13 * 3);
  std::vector<int> cells(26, -1), predictions(26, -1), bursts(26, -1), active(13, -1);
  const auto step = [&](int t, std::vector<std::pair<int, int>> group) {
    for (auto [col, cell] : group) cells[idx_cell_time(1, col, cell, t % 2)] = t;
    pooler.update_distal(t, group, cells, predictions, cells, active, bursts, distal);
  };
  step(1, {{0, 0}, {1, 0}, {2, 0}});
  step(2, {{3, 0}, {4, 0}, {5, 0}});
  step(3, {{6, 0}, {7, 0}, {8, 0}});
  step(4, {{9, 0}, {10, 0}, {11, 0}});
  for (int col : {6, 9, 12}) predictions[2 * col] = 4;
  step(5, {{6, 0}, {9, 0}, {12, 0}});
  for (int group = 0; group < 4; ++group) {
    const int t = 6 + group;
    for (int col = 3 * group; col < 3 * group + 3; ++col) cells[2 * col] = t;
    predictor.calculate_predict_cells(t, cells, distal);
    const auto& fired = predictor.get_active_segs_time();
    EXPECT_EQ(fired[6] == t, group == 0);
    EXPECT_EQ(fired[9] == t, group == 1);
    EXPECT_EQ(fired[12] == t, group == 2);
  }
}

TEST(TemporalPooler, JoinOnlyWhenBothGroupsShareAMajority) {
  // At t=6 column 6 returns from t=3 and column 10 from t=4. A majority
  // shared between t=3 and t=4 should link both returns to t=1. With
  // exactly half shared, only the ordinary two-step return applies.
  for (bool majority : {false, true}) {
    SCOPED_TRACE(majority);
    TemporalPoolerCalculator::Config cfg;
    cfg.num_columns = 14;
    cfg.cells_per_column = cfg.num_pot_synapses = cfg.max_segments_per_cell = 1;
    cfg.max_synapses_per_segment = 3;
    cfg.seq_permanence_inc = 0.1f;
    cfg.new_syn_permanence = 0.3f;
    cfg.connect_permanence = 0.2f;
    cfg.unique_sequence_targets = cfg.use_repeat_context = true;
    TemporalPoolerCalculator pooler(cfg);
    sequence_pooler::PredictCellsCalculator predictor({14, 1, 1, 3, cfg.connect_permanence, 2});
    std::vector<DistalSynapse> distal(14 * 3);
    std::vector<int> cells(28, -1), predictions(28, -1), bursts(28, -1), active(14, -1);
    const auto step = [&](int t, std::initializer_list<int> columns) {
      std::vector<std::pair<int, int>> group;
      for (int c : columns) {
        cells[2 * c + t % 2] = t;
        group.emplace_back(c, 0);
      }
      pooler.update_distal(t, group, cells, predictions, cells, active, bursts, distal);
    };
    step(1, {0, 1, 2});
    step(2, {3, 4, 5});
    step(3, {6, 7, 8, 9});
    step(4, {7, 8, majority ? 9 : 11, 10});
    step(5, {12, 13});
    predictions[12] = predictions[20] = 5;
    step(6, {6, 10});
    for (int c = 0; c < 3; ++c) cells[2 * c] = 7;
    predictor.calculate_predict_cells(7, cells, distal);
    const auto& fired = predictor.get_active_segs_time();
    EXPECT_EQ(fired[6] == 7, majority);
    EXPECT_EQ(fired[10] == 7, majority);
    for (int c = 3; c < 6; ++c) cells[2 * c] = 8;
    predictor.calculate_predict_cells(8, cells, distal);
    EXPECT_NE(fired[6], 8);
    EXPECT_EQ(fired[10] == 8, !majority);
  }
}

TEST(TemporalPooler, NewSegmentCanMixCellsFromDifferentSteps) {
  // 1. Present A={0,1}, B={2,3,4}, C={5,6}. A sequence segment predicts cell 5 from B.
  // 2. Replay each group after the pooler creates a second segment on cell 5.
  // Pass: the new segment targets A and C, skips B and needs three targets together.
  TemporalPoolerCalculator::Config cfg;
  cfg.num_columns = 7;
  cfg.cells_per_column = cfg.num_pot_synapses = 1;
  cfg.max_segments_per_cell = 2;
  cfg.max_synapses_per_segment = 4;
  cfg.seq_permanence_inc = 0.1f;
  cfg.new_syn_permanence = 0.3f;
  cfg.connect_permanence = 0.2f;
  cfg.unique_sequence_targets = true;
  TemporalPoolerCalculator pooler(cfg);
  sequence_pooler::PredictCellsCalculator predictor({7, 1, 2, 4, cfg.connect_permanence, 2});
  const int sequence = idx_cell_seg(1, 2, 5, 0, 0);
  const int pooling = idx_cell_seg(1, 2, 5, 0, 1);
  std::vector<DistalSynapse> distal(7 * 2 * 4);
  std::vector<int> cells(14, -1), claimed(14, -1), bursts(14, -1);
  claimed[sequence] = 0;
  for (int i = 0; i < 3; ++i) distal[sequence * 4 + i] = {2 + i, 0, 0.3f};
  const auto step = [&](int t, const std::vector<std::pair<int, int>>& group) {
    for (auto [col, cell] : group) cells[idx_cell_time(1, col, cell, 0)] = t;
    predictor.calculate_predict_cells(t, cells, distal);
    pooler.update_distal(t, group, cells, predictor.get_predict_cells_time(), cells,
                         predictor.get_active_segs_time(), bursts, distal, claimed);
  };
  step(1, {{0, 0}, {1, 0}});
  step(2, {{2, 0}, {3, 0}, {4, 0}});
  ASSERT_EQ(predictor.get_active_segs_time()[sequence], 2);
  step(3, {{5, 0}, {6, 0}});
  std::set<int> targets;
  for (int i = 0; i < 4; ++i) {
    const auto& syn = distal[pooling * 4 + i];
    ASSERT_GT(syn.perm, cfg.connect_permanence);
    targets.insert(syn.target_col);
  }
  EXPECT_EQ(targets, (std::set<int>{0, 1, 5, 6}));
  for (auto& stamp : cells) {
    if (stamp > 0) stamp += 3;
  }
  for (int t = 4; t <= 6; ++t) {
    predictor.calculate_predict_cells(t, cells, distal);
    EXPECT_NE(predictor.get_active_segs_time()[pooling], t);
  }
  // Three connected targets together must fire the same segment.
  cells[0] = cells[2] = cells[12] = 7;
  predictor.calculate_predict_cells(7, cells, distal);
  EXPECT_EQ(predictor.get_active_segs_time()[pooling], 7);
}

TEST(TemporalPooler, ProtectsFiredReinforcedSegmentFromUnrelatedReplacement) {
  // One slot, one target. Test both sides of the reinforcement threshold,
  // a never-fired slot, a matching update and the original allocator.
  enum Case { Protected, Weak, Unfired, Matching, Legacy };
  for (Case scenario : {Protected, Weak, Unfired, Matching, Legacy}) {
    SCOPED_TRACE(scenario);
    TemporalPoolerCalculator::Config cfg;
    cfg.num_columns = 3;
    cfg.cells_per_column = cfg.num_pot_synapses = cfg.max_synapses_per_segment = 1;
    cfg.max_segments_per_cell = 1;
    cfg.seq_permanence_inc = 0.1f;
    cfg.new_syn_permanence = 0.3f;
    cfg.connect_permanence = 0.2f;
    cfg.unique_sequence_targets = true;
    cfg.use_repeat_context = scenario != Legacy;
    TemporalPoolerCalculator tp(cfg);
    std::vector<DistalSynapse> synapses(3);
    synapses[0] = {scenario == Matching ? 1 : 2, 0, scenario == Weak ? 0.3f : 0.5f};
    const std::vector<int> unused(6, -1);
    tp.update_distal(2, {{1, 0}}, unused, {1, -1, -1, -1, -1, -1},
                     {2, -1, 2, -1, -1, -1}, {scenario == Unfired ? -1 : 1, -1, -1},
                     unused, synapses);
    EXPECT_EQ(synapses[0].target_col, scenario == Protected ? 2 : 1);
    EXPECT_FLOAT_EQ(synapses[0].perm, scenario == Protected ? 0.5f : scenario == Matching ? 0.6f : 0.3f);
    EXPECT_EQ(tp.last_distal_update_time(0, 0, 0), scenario == Protected ? -1 : 2);
  }
}

TEST(TemporalPooler, protects_sequence_segments_even_before_they_fire) {
  // 1. Reserve slot 0 for sequence memory. Let it match the pooling context.
  // 2. Repeat with no match, then reserve both slots.
  // Pass: only slot 1 can change. With both reserved, neither changes.
  TemporalPoolerCalculator::Config cfg;
  cfg.num_columns = 2;
  cfg.cells_per_column = cfg.num_pot_synapses = cfg.max_synapses_per_segment = 1;
  cfg.max_segments_per_cell = 2;
  cfg.seq_permanence_inc = 0.1f;
  cfg.new_syn_permanence = 0.3f;
  for (bool matches : {true, false}) {
    TemporalPoolerCalculator tp(cfg);
    const int target = matches ? 1 : 0;
    std::vector<DistalSynapse> synapses(4);
    synapses[0] = {target, 0, 0.5f};
    std::vector<int> claimed{1, -1, -1, -1};
    const std::vector<int> unused(4, -1);
    auto step = [&](int t) {
      tp.update_distal(t, {{1, 0}}, unused, {t - 1, -1, -1, -1},
                       {t, -1, t, -1}, unused, unused, synapses, claimed);
    };
    step(2);
    EXPECT_EQ(synapses[0].target_col, target);
    EXPECT_FLOAT_EQ(synapses[0].perm, 0.5f);
    EXPECT_EQ(synapses[1].target_col, 1);
    EXPECT_FLOAT_EQ(synapses[1].perm, 0.3f);
    claimed[1] = 3;
    step(3);
    EXPECT_FLOAT_EQ(synapses[0].perm, 0.5f);
    EXPECT_FLOAT_EQ(synapses[1].perm, 0.3f);
    EXPECT_EQ(tp.last_distal_update_time(0, 0, 0), -1);
    EXPECT_EQ(tp.last_distal_update_time(0, 0, 1), 2);
  }
}

TEST(TemporalPooler, distal_reinforces_best_matching_segment) {
  TemporalPoolerCalculator tp(TemporalPoolerCalculator::Config{
      /*num_columns=*/2,
      /*cells_per_column=*/2,
      /*max_segments_per_cell=*/1,
      /*max_synapses_per_segment=*/2,
      /*num_pot_synapses=*/1,
      /*spatial_permanence_inc=*/0.0f,
      /*active_predict_proximal_scale=*/0.25f,
      /*prev_predict_proximal_scale=*/0.0f,
      /*seq_permanence_inc=*/0.1f,
      /*seq_permanence_dec=*/0.0f,
      /*min_num_syn_threshold=*/0,
      /*new_syn_permanence=*/0.3f,
      /*connect_permanence=*/0.2f,
  });
  tp.set_proximal_reinforcement_scales(/*active_predict_scale=*/1.0f,
                                       /*prev_predict_scale=*/0.0f);

  // Distal synapses: shape (num_columns=2, cells=2, seg=1, syn=2)
  std::vector<DistalSynapse> distal(2 * 2 * 1 * 2);
  // Origin cell: (col0, cell0, seg0)
  distal[0] = DistalSynapse{/*target_col=*/1, /*target_cell=*/1, /*perm=*/0.5f};
  distal[1] = DistalSynapse{/*target_col=*/0, /*target_cell=*/1, /*perm=*/0.5f};

  // time history tensors: (2,2,2) => 8
  std::vector<int> learn_cells_time(2 * 2 * 2, -1);
  std::vector<int> active_cells_time(2 * 2 * 2, -1);
  std::vector<int> predict_cells_time(2 * 2 * 2, -1);
  std::vector<int> active_segs_time(2 * 2 * 1, -1);
  std::vector<int> burst_cols_time(2 * 2, -1);

  // Make (col0,cell0) segment-backed predictive at t=1 and active at t=2.
  active_cells_time[idx_cell_time(2, 0, 0, 0)] = 2;
  predict_cells_time[idx_cell_time(2, 0, 0, 0)] = 1;
  active_segs_time[idx_cell_seg(2, 1, 0, 0, 0)] = 1;

  // Make target (col1,cell1) active at t=2, so syn0 counts as active synapse for reinforcement.
  active_cells_time[idx_cell_time(2, 1, 1, 0)] = 2;

  // Ensure (col1,cell1) enters learning at t=2 so it's in the prev2 set used for best-match selection.
  std::vector<std::pair<int, int>> new_learn_cells_list = {{1, 1}};

  tp.update_distal(/*time_step=*/2,
                   new_learn_cells_list,
                   learn_cells_time,
                   predict_cells_time,
                   active_cells_time,
                   active_segs_time,
                   burst_cols_time,
                   distal);

  // Synapse 0 should have been incremented because its endpoint was active at time 2.
  EXPECT_FLOAT_EQ(distal[0].perm, 0.6f);
  EXPECT_EQ(tp.last_distal_update_time(0, 0, 0), 2);
  EXPECT_EQ(tp.last_distal_update_time(1, 0, 0), -1);
}

TEST(TemporalPooler, burst_activity_does_not_authorize_learning) {
  TemporalPoolerCalculator tp(TemporalPoolerCalculator::Config{
      /*num_columns=*/1,
      /*cells_per_column=*/1,
      /*max_segments_per_cell=*/1,
      /*max_synapses_per_segment=*/1,
      /*num_pot_synapses=*/1,
      /*spatial_permanence_inc=*/0.04f,
      /*active_predict_proximal_scale=*/0.25f,
      /*prev_predict_proximal_scale=*/0.0f,
      /*seq_permanence_inc=*/0.1f,
      /*seq_permanence_dec=*/0.0f,
      /*min_num_syn_threshold=*/0,
      /*new_syn_permanence=*/0.3f,
      /*connect_permanence=*/0.2f,
  });
  tp.set_proximal_reinforcement_scales(/*active_predict_scale=*/1.0f,
                                       /*prev_predict_scale=*/0.0f);

  std::vector<DistalSynapse> distal(1, DistalSynapse{0, 0, 0.4f});
  std::vector<int> learn_cells_time(2, -1);
  std::vector<int> active_cells_time(2, -1);
  std::vector<int> predict_cells_time(2, -1);
  std::vector<int> active_segs_time(1, -1);
  std::vector<int> burst_cols_time(2, -1);

  // The cell was predictive at t=1 (segment stamped at t=1) and is active at
  // t=2, but the column is bursting at t=2. That is a continuing burst: the
  // activity came from the burst, not from the prediction, so it must not
  // authorize distal or proximal temporal-pooling learning.
  active_cells_time[idx_cell_time(1, 0, 0, 0)] = 2;
  predict_cells_time[idx_cell_time(1, 0, 0, 0)] = 1;
  active_segs_time[idx_cell_seg(1, 1, 0, 0, 0)] = 1;
  burst_cols_time[0] = 2;
  tp.update_distal(/*time_step=*/2,
                   /*new_learn_cells_list=*/{},
                   learn_cells_time,
                   predict_cells_time,
                   active_cells_time,
                   active_segs_time,
                   burst_cols_time,
                   distal);

  std::vector<float> proximal_perm = {0.2f};
  const auto stats = tp.update_proximal(
      /*support_time=*/2, /*col_pot_inputs01=*/{1}, proximal_perm);

  EXPECT_EQ(stats.reinforced_columns, 0);
  EXPECT_FLOAT_EQ(proximal_perm[0], 0.2f);
  EXPECT_FLOAT_EQ(distal[0].perm, 0.4f);
}

TEST(TemporalPooler, burst_generated_prediction_does_not_authorize_learning) {
  TemporalPoolerCalculator tp(TemporalPoolerCalculator::Config{
      /*num_columns=*/2,
      /*cells_per_column=*/1,
      /*max_segments_per_cell=*/1,
      /*max_synapses_per_segment=*/1,
      /*num_pot_synapses=*/1,
      /*spatial_permanence_inc=*/0.1f,
      /*active_predict_proximal_scale=*/1.0f,
      /*prev_predict_proximal_scale=*/0.0f,
      /*seq_permanence_inc=*/0.1f,
      /*seq_permanence_dec=*/0.0f,
      /*min_num_syn_threshold=*/0,
      /*new_syn_permanence=*/0.3f,
      /*connect_permanence=*/0.2f,
  });

  std::vector<DistalSynapse> distal(2, DistalSynapse{0, 0, 0.0f});
  distal[0] = DistalSynapse{/*target_col=*/1, /*target_cell=*/0, /*perm=*/0.4f};

  std::vector<int> learn_cells_time(2 * 1 * 2, -1);
  std::vector<int> active_cells_time(2 * 1 * 2, -1);
  std::vector<int> predict_cells_time(2 * 1 * 2, -1);
  std::vector<int> active_segs_time(2 * 1 * 1, -1);
  std::vector<int> burst_cols_time(2 * 2, -1);

  // t=628: column 0 bursts. Predict-cells can mark its cell predictive later
  // in this step, but that prediction did not prevent the burst.
  active_cells_time[idx_cell_time(1, 0, 0, 0)] = 628;
  predict_cells_time[idx_cell_time(1, 0, 0, 0)] = 628;
  active_segs_time[idx_cell_seg(1, 1, 0, 0, 0)] = 628;
  burst_cols_time[0] = 628;
  tp.update_distal(/*time_step=*/628,
                   /*new_learn_cells_list=*/{},
                   learn_cells_time,
                   predict_cells_time,
                   active_cells_time,
                   active_segs_time,
                   burst_cols_time,
                   distal);

  // t=629: model the prediction produced after the t=628 burst, followed by
  // another burst. The new learning cell supplies a matching prev2 target, so
  // the distal synapse would be reinforced without the burst guard.
  active_cells_time[idx_cell_time(1, 0, 0, 1)] = 629;
  burst_cols_time[1] = 629;
  learn_cells_time[idx_cell_time(1, 1, 0, 0)] = 629;
  tp.update_distal(/*time_step=*/629,
                   /*new_learn_cells_list=*/{{1, 0}},
                   learn_cells_time,
                   predict_cells_time,
                   active_cells_time,
                   active_segs_time,
                   burst_cols_time,
                   distal);

  std::vector<float> proximal_perm = {0.2f, 0.2f};
  const auto stats = tp.update_proximal(
      /*support_time=*/629, /*col_pot_inputs01=*/{1, 0}, proximal_perm);

  EXPECT_FLOAT_EQ(distal[0].perm, 0.4f);
  EXPECT_EQ(stats.reinforced_columns, 0);
  EXPECT_EQ(stats.reinforced_inputs, 0);
  EXPECT_FLOAT_EQ(proximal_perm[0], 0.2f);
}

TEST(TemporalPooler, distal_decrements_inactive_synapses) {
  // Verify that when a segment is reinforced for an active-predictive cell,
  // synapses whose target cells are NOT active get decremented by seq_permanence_dec.
  TemporalPoolerCalculator tp(TemporalPoolerCalculator::Config{
      /*num_columns=*/2,
      /*cells_per_column=*/2,
      /*max_segments_per_cell=*/1,
      /*max_synapses_per_segment=*/2,
      /*num_pot_synapses=*/1,
      /*spatial_permanence_inc=*/0.0f,
      /*active_predict_proximal_scale=*/0.25f,
      /*prev_predict_proximal_scale=*/0.0f,
      /*seq_permanence_inc=*/0.1f,
      /*seq_permanence_dec=*/0.05f,
      /*min_num_syn_threshold=*/0,
      /*new_syn_permanence=*/0.3f,
      /*connect_permanence=*/0.2f,
  });

  // Distal synapses: shape (num_columns=2, cells=2, seg=1, syn=2)
  std::vector<DistalSynapse> distal(2 * 2 * 1 * 2, DistalSynapse{0, 0, 0.0f});
  // Origin cell: (col0, cell0, seg0)
  // syn0: target (col1, cell1) -- will be active => should be incremented
  distal[0] = DistalSynapse{/*target_col=*/1, /*target_cell=*/1, /*perm=*/0.5f};
  // syn1: target (col0, cell1) -- will NOT be active => should be decremented
  distal[1] = DistalSynapse{/*target_col=*/0, /*target_cell=*/1, /*perm=*/0.5f};

  // time history tensors: (2,2,2) => 8
  std::vector<int> learn_cells_time(2 * 2 * 2, -1);
  std::vector<int> active_cells_time(2 * 2 * 2, -1);
  std::vector<int> predict_cells_time(2 * 2 * 2, -1);
  std::vector<int> active_segs_time(2 * 2 * 1, -1);
  std::vector<int> burst_cols_time(2 * 2, -1);

  // Make (col0,cell0) segment-backed predictive at t=1 and active at t=2.
  active_cells_time[idx_cell_time(2, 0, 0, 0)] = 2;
  predict_cells_time[idx_cell_time(2, 0, 0, 0)] = 1;
  active_segs_time[idx_cell_seg(2, 1, 0, 0, 0)] = 1;

  // Make target (col1,cell1) active at t=2, so syn0 is "active" for reinforcement.
  // Do NOT make (col0,cell1) active, so syn1 is "inactive".
  active_cells_time[idx_cell_time(2, 1, 1, 0)] = 2;

  // Ensure (col1,cell1) enters learning at t=2 so it's in the prev2 set.
  std::vector<std::pair<int, int>> new_learn_cells_list = {{1, 1}};

  tp.update_distal(/*time_step=*/2,
                   new_learn_cells_list,
                   learn_cells_time,
                   predict_cells_time,
                   active_cells_time,
                   active_segs_time,
                   burst_cols_time,
                   distal);

  // syn0: target was active => incremented: 0.5 + 0.1 = 0.6
  EXPECT_FLOAT_EQ(distal[0].perm, 0.6f);
  // syn1: target was NOT active => decremented: 0.5 - 0.05 = 0.45
  EXPECT_FLOAT_EQ(distal[1].perm, 0.45f);
}

TEST(TemporalPooler, distal_replaces_dead_synapses) {
  // Verify that when an inactive synapse's permanence decays to 0, it gets replaced
  // with a new synapse targeting a recent learning cell.
  TemporalPoolerCalculator tp(TemporalPoolerCalculator::Config{
      /*num_columns=*/2,
      /*cells_per_column=*/2,
      /*max_segments_per_cell=*/1,
      /*max_synapses_per_segment=*/2,
      /*num_pot_synapses=*/1,
      /*spatial_permanence_inc=*/0.0f,
      /*active_predict_proximal_scale=*/0.25f,
      /*prev_predict_proximal_scale=*/0.0f,
      /*seq_permanence_inc=*/0.1f,
      /*seq_permanence_dec=*/0.1f, // large enough to kill the synapse in one step
      /*min_num_syn_threshold=*/0,
      /*new_syn_permanence=*/0.3f,
      /*connect_permanence=*/0.2f,
  });

  // Distal synapses: shape (num_columns=2, cells=2, seg=1, syn=2)
  std::vector<DistalSynapse> distal(2 * 2 * 1 * 2, DistalSynapse{0, 0, 0.0f});
  // Origin cell: (col0, cell0, seg0)
  // syn0: target (col1, cell1) -- will be active => incremented
  distal[0] = DistalSynapse{/*target_col=*/1, /*target_cell=*/1, /*perm=*/0.5f};
  // syn1: target (col0, cell1) -- NOT active, perm=0.05 => will decay to 0 and get replaced
  distal[1] = DistalSynapse{/*target_col=*/0, /*target_cell=*/1, /*perm=*/0.05f};

  std::vector<int> learn_cells_time(2 * 2 * 2, -1);
  std::vector<int> active_cells_time(2 * 2 * 2, -1);
  std::vector<int> predict_cells_time(2 * 2 * 2, -1);
  std::vector<int> active_segs_time(2 * 2 * 1, -1);
  std::vector<int> burst_cols_time(2 * 2, -1);

  // Make (col0,cell0) segment-backed predictive at t=1 and active at t=2.
  active_cells_time[idx_cell_time(2, 0, 0, 0)] = 2;
  predict_cells_time[idx_cell_time(2, 0, 0, 0)] = 1;
  active_segs_time[idx_cell_seg(2, 1, 0, 0, 0)] = 1;

  // Make target (col1,cell1) active at t=2 (so syn0 is "active").
  active_cells_time[idx_cell_time(2, 1, 1, 0)] = 2;

  // Provide a learning cell so there is a candidate for replacement.
  std::vector<std::pair<int, int>> new_learn_cells_list = {{1, 1}};

  tp.update_distal(/*time_step=*/2,
                   new_learn_cells_list,
                   learn_cells_time,
                   predict_cells_time,
                   active_cells_time,
                   active_segs_time,
                   burst_cols_time,
                   distal);

  // syn0: active => incremented
  EXPECT_FLOAT_EQ(distal[0].perm, 0.6f);

  // syn1: was 0.05, decremented by 0.1 => would be -0.05, clamped to 0 => replaced.
  // The replacement synapse should have new_syn_permanence (0.3) and target a prev2 cell.
  EXPECT_FLOAT_EQ(distal[1].perm, 0.3f);
  // The replacement should target a cell from prev2_cells (which includes (1,1)).
  EXPECT_EQ(distal[1].target_col, 1);
  EXPECT_EQ(distal[1].target_cell, 1);
}

TEST(TemporalPooler, distal_reuses_subconnected_prev2_segment) {
  TemporalPoolerCalculator tp(TemporalPoolerCalculator::Config{
      /*num_columns=*/2,
      /*cells_per_column=*/2,
      /*max_segments_per_cell=*/1,
      /*max_synapses_per_segment=*/2,
      /*num_pot_synapses=*/1,
      /*spatial_permanence_inc=*/0.0f,
      /*active_predict_proximal_scale=*/0.25f,
      /*prev_predict_proximal_scale=*/0.0f,
      /*seq_permanence_inc=*/0.04f,
      /*seq_permanence_dec=*/0.02f,
      /*min_num_syn_threshold=*/0,
      /*new_syn_permanence=*/0.1f,
      /*connect_permanence=*/0.2f,
  });

  std::vector<DistalSynapse> distal(2 * 2 * 1 * 2, DistalSynapse{0, 0, 0.0f});
  // Origin cell: (col0, cell0, seg0)
  // syn0 is sub-connected and matches the prev2 set. It is intentionally NOT
  // active now; TP distal should reinforce the selected prev2 context, not the
  // current active context.
  distal[0] = DistalSynapse{/*target_col=*/1, /*target_cell=*/1, /*perm=*/0.1f};
  // syn1 is sub-connected and active now, but outside the prev2 set, so it should
  // decay instead of being rewarded.
  distal[1] = DistalSynapse{/*target_col=*/0, /*target_cell=*/1, /*perm=*/0.1f};

  std::vector<int> learn_cells_time(2 * 2 * 2, -1);
  std::vector<int> active_cells_time(2 * 2 * 2, -1);
  std::vector<int> predict_cells_time(2 * 2 * 2, -1);
  std::vector<int> active_segs_time(2 * 2 * 1, -1);
  std::vector<int> burst_cols_time(2 * 2, -1);

  // Make the origin cell segment-backed predictive at t=1 and active at t=2.
  active_cells_time[idx_cell_time(2, 0, 0, 0)] = 2;
  predict_cells_time[idx_cell_time(2, 0, 0, 0)] = 1;
  active_segs_time[idx_cell_seg(2, 1, 0, 0, 0)] = 1;

  // Make syn1's endpoint active now to prove current activity is not the TP distal
  // reinforcement criterion.
  active_cells_time[idx_cell_time(2, 0, 1, 0)] = 2;
  std::vector<std::pair<int, int>> new_learn_cells_list = {{1, 1}};

  tp.update_distal(/*time_step=*/2,
                   new_learn_cells_list,
                   learn_cells_time,
                   predict_cells_time,
                   active_cells_time,
                   active_segs_time,
                   burst_cols_time,
                   distal);

  // The segment should be reused and reinforced, not overwritten just because it is
  // still below connect_permanence.
  EXPECT_EQ(distal[0].target_col, 1);
  EXPECT_EQ(distal[0].target_cell, 1);
  EXPECT_FLOAT_EQ(distal[0].perm, 0.14f);
  EXPECT_EQ(distal[1].target_col, 0);
  EXPECT_EQ(distal[1].target_cell, 1);
  EXPECT_FLOAT_EQ(distal[1].perm, 0.08f);
}

TEST(TemporalPooler, proximal_update_applies_once_for_multiple_active_predict_cells) {
  TemporalPoolerCalculator tp(TemporalPoolerCalculator::Config{
      /*num_columns=*/2,
      /*cells_per_column=*/3,
      /*max_segments_per_cell=*/1,
      /*max_synapses_per_segment=*/2,
      /*num_pot_synapses=*/3,
      /*spatial_permanence_inc=*/0.04f,
      /*active_predict_proximal_scale=*/1.0f,
      /*prev_predict_proximal_scale=*/0.0f,
      /*seq_permanence_inc=*/0.04f,
      /*seq_permanence_dec=*/0.02f,
      /*min_num_syn_threshold=*/0,
      /*new_syn_permanence=*/0.1f,
      /*connect_permanence=*/0.2f,
  });

  std::vector<DistalSynapse> distal(2 * 3 * 1 * 2, DistalSynapse{0, 0, 0.0f});
  std::vector<int> learn_cells_time(2 * 3 * 2, -1);
  std::vector<int> active_cells_time(2 * 3 * 2, -1);
  std::vector<int> predict_cells_time(2 * 3 * 2, -1);
  std::vector<int> active_segs_time(2 * 3 * 1, -1);
  std::vector<int> burst_cols_time(2 * 2, -1);

  // Two cells in column 0 are active-predict at t=2. Column 1 has only a
  // generic prediction, so it should not receive TP proximal reinforcement.
  active_cells_time[idx_cell_time(3, 0, 0, 0)] = 2;
  active_cells_time[idx_cell_time(3, 0, 1, 0)] = 2;
  predict_cells_time[idx_cell_time(3, 0, 0, 0)] = 1;
  predict_cells_time[idx_cell_time(3, 0, 1, 0)] = 1;
  predict_cells_time[idx_cell_time(3, 1, 0, 0)] = 1;
  active_segs_time[idx_cell_seg(3, 1, 0, 0, 0)] = 1;
  active_segs_time[idx_cell_seg(3, 1, 0, 1, 0)] = 1;

  tp.update_distal(/*time_step=*/2,
                   /*new_learn_cells_list=*/{},
                   learn_cells_time,
                   predict_cells_time,
                   active_cells_time,
                   active_segs_time,
                   burst_cols_time,
                   distal);

  std::vector<int> pot_inputs = {
      1, 0, 1, // col0
      1, 1, 1  // col1
  };
  std::vector<float> proximal_perm = {
      0.25f, 0.0f, 0.35f, // col0
      0.0f, 0.0f, 0.0f    // col1
  };
  const auto stats =
      tp.update_proximal(/*support_time=*/2,
                         pot_inputs,
                         proximal_perm);

  EXPECT_EQ(stats.reinforced_inputs, 2);
  EXPECT_EQ(stats.reinforced_columns, 1);
  // Two active-predict cells in col0 authorize one 0.04 column-level increase.
  // Col1 has a generic prediction only, so it is unchanged.
  EXPECT_FLOAT_EQ(proximal_perm[0], 0.29f);
  EXPECT_FLOAT_EQ(proximal_perm[1], 0.0f);
  EXPECT_FLOAT_EQ(proximal_perm[2], 0.39f);
  EXPECT_FLOAT_EQ(proximal_perm[3], 0.0f);
  EXPECT_FLOAT_EQ(proximal_perm[4], 0.0f);
  EXPECT_FLOAT_EQ(proximal_perm[5], 0.0f);

  std::vector<float> stale_perm(2 * 3, 0.0f);
  EXPECT_EQ(tp.update_proximal(/*support_time=*/1,
                               pot_inputs,
                               stale_perm).reinforced_inputs,
            0);
  EXPECT_FLOAT_EQ(stale_perm[0], 0.0f);
  EXPECT_FLOAT_EQ(stale_perm[2], 0.0f);
}

namespace {

// Shared setup for the prev-predict proximal tests.
// Two columns, two cells each, one segment per cell, three proximal inputs.
struct PrevPredictFixture {
  TemporalPoolerCalculator tp{TemporalPoolerCalculator::Config{
      /*num_columns=*/2,
      /*cells_per_column=*/2,
      /*max_segments_per_cell=*/1,
      /*max_synapses_per_segment=*/2,
      /*num_pot_synapses=*/3,
      /*spatial_permanence_inc=*/0.04f,
      /*active_predict_proximal_scale=*/0.0f,
      /*prev_predict_proximal_scale=*/1.0f,
      /*seq_permanence_inc=*/0.04f,
      /*seq_permanence_dec=*/0.02f,
      /*min_num_syn_threshold=*/0,
      /*new_syn_permanence=*/0.1f,
      /*connect_permanence=*/0.2f,
  }};
  std::vector<DistalSynapse> distal{std::vector<DistalSynapse>(2 * 2 * 1 * 2, DistalSynapse{0, 0, 0.0f})};
  std::vector<int> learn_cells_time{std::vector<int>(2 * 2 * 2, -1)};
  std::vector<int> active_cells_time{std::vector<int>(2 * 2 * 2, -1)};
  std::vector<int> predict_cells_time{std::vector<int>(2 * 2 * 2, -1)};
  std::vector<int> active_segs_time{std::vector<int>(2 * 2 * 1, -1)};
  std::vector<int> burst_cols_time{std::vector<int>(2 * 2, -1)};
  // Column 0 wins at t=3. Column 1 does not.
  std::vector<uint8_t> col_active{1, 0};
  std::vector<int> pot_inputs{
      1, 1, 1, // col0
      0, 1, 1  // col1
  };
  std::vector<float> proximal_perm{
      0.0f, 0.0f, 0.0f,  // col0
      0.0f, 0.17f, 0.0f  // col1
  };

  TemporalPoolerCalculator::ProximalUpdateStats run(int t) {
    tp.update_distal(t, /*new_learn_cells_list=*/{}, learn_cells_time, predict_cells_time,
                     active_cells_time, active_segs_time, burst_cols_time, distal);
    return tp.update_proximal(t, pot_inputs, proximal_perm, &col_active,
                              &predict_cells_time);
  }
};

} // namespace

TEST(TemporalPooler, proximal_update_reinforces_column_predicted_at_t_minus_1_that_lost_inhibition) {
  PrevPredictFixture f;

  // 1. Column 1 wins as predicted at t=2 and predicts again.
  // 2. It loses at t=3.
  // Pass: active inputs earn the full increase of 0.04.
  f.col_active = {0, 1};
  f.active_cells_time[idx_cell_time(2, 1, 0, 0)] = 2;
  f.predict_cells_time[idx_cell_time(2, 1, 0, 1)] = 1;
  f.predict_cells_time[idx_cell_time(2, 1, 0, 0)] = 2;
  f.active_segs_time[idx_cell_seg(2, 1, 1, 0, 0)] = 2;
  f.run(2);
  f.col_active = {1, 0};

  const auto stats = f.run(/*t=*/3);

  EXPECT_EQ(stats.reinforced_columns, 1);
  EXPECT_EQ(stats.reinforced_inputs, 2);
  EXPECT_EQ(stats.newly_connected, 1);
  EXPECT_FLOAT_EQ(f.proximal_perm[3], 0.0f);   // inactive input is unchanged
  EXPECT_FLOAT_EQ(f.proximal_perm[4], 0.21f);  // crosses connect_permanence 0.2
  EXPECT_FLOAT_EQ(f.proximal_perm[5], 0.04f);
  // Column 0 won at t=3. It had no active-predict support, so it is unchanged.
  EXPECT_FLOAT_EQ(f.proximal_perm[0], 0.0f);
  EXPECT_FLOAT_EQ(f.proximal_perm[1], 0.0f);
  EXPECT_FLOAT_EQ(f.proximal_perm[2], 0.0f);
}

TEST(TemporalPooler, carried_and_bursting_wins_do_not_earn_full_credit) {
  // 1. Carry a previous win or burst at t=2. Predict another win.
  // 2. Lose at t=3.
  // Pass: the column still learns, but the increase is only 0.02.
  for (bool burst : {false, true}) {
    PrevPredictFixture f;
    f.col_active = {0, 1};
    const int i = idx_cell_time(2, 1, 0, 0);
    f.predict_cells_time[i] = 2;
    f.active_cells_time[i] = 2;
    if (burst) {
      f.active_cells_time[idx_cell_time(2, 1, 1, 0)] = 2;
      f.burst_cols_time[2] = 2;
    } else {
      f.active_cells_time[i + 1] = 1;
      f.predict_cells_time[i + 1] = 1;
    }
    f.run(2);
    f.col_active = {1, 0};
    EXPECT_EQ(f.run(3).newly_connected, 0);
    EXPECT_FLOAT_EQ(f.proximal_perm[4], 0.19f);
    EXPECT_FLOAT_EQ(f.proximal_perm[5], 0.02f);
  }
}

TEST(TemporalPooler, proximal_update_ignores_prediction_made_at_current_timestep) {
  PrevPredictFixture f;

  // Column 1 is predictive at t=3 (forecasting t=4). That is not evidence that
  // the column should have won at t=3, so it must not learn the input at t=3.
  f.predict_cells_time[idx_cell_time(2, 1, 0, 0)] = 3;
  f.active_segs_time[idx_cell_seg(2, 1, 1, 0, 0)] = 3;

  const auto stats = f.run(/*t=*/3);

  EXPECT_EQ(stats.reinforced_columns, 0);
  EXPECT_EQ(stats.reinforced_inputs, 0);
  EXPECT_FLOAT_EQ(f.proximal_perm[4], 0.17f);
  EXPECT_FLOAT_EQ(f.proximal_perm[5], 0.0f);
}

TEST(TemporalPooler, proximal_update_prev_prediction_survives_segment_stamp_overwrite) {
  PrevPredictFixture f;

  // Column 1, cell 0 was predictive at t=2 and again at t=3. Its one segment
  // fired at both steps. `active_segs_time` holds one stamp per segment, so by
  // the time the pooler runs at t=3 the stamp reads 3 and the t=2 evidence is
  // gone from that tensor. The prediction at t=2 is still real and must still
  // teach the column the input at t=3.
  f.predict_cells_time[idx_cell_time(2, 1, 0, 0)] = 2;
  f.predict_cells_time[idx_cell_time(2, 1, 0, 1)] = 3;
  f.active_segs_time[idx_cell_seg(2, 1, 1, 0, 0)] = 3;

  const auto stats = f.run(/*t=*/3);

  EXPECT_EQ(stats.reinforced_columns, 1);
  EXPECT_EQ(stats.reinforced_inputs, 2);
  // The prediction survives, but the column did not win at t=2.
  EXPECT_FLOAT_EQ(f.proximal_perm[4], 0.19f);
  EXPECT_FLOAT_EQ(f.proximal_perm[5], 0.02f);
}

TEST(TemporalPooler, proximal_update_prev_prediction_does_not_apply_to_winning_column) {
  PrevPredictFixture f;

  // Column 0 was predicted at t=2 and won at t=3, but it bursts at t=3, so it
  // has no active-predict support. It won, so the prev-predict path does not
  // apply either. No column changes.
  f.predict_cells_time[idx_cell_time(2, 0, 0, 0)] = 2;
  f.active_segs_time[idx_cell_seg(2, 1, 0, 0, 0)] = 2;
  f.active_cells_time[idx_cell_time(2, 0, 0, 0)] = 3;
  f.active_cells_time[idx_cell_time(2, 0, 1, 0)] = 3;
  f.burst_cols_time[0] = 3;

  const auto stats = f.run(/*t=*/3);

  EXPECT_EQ(stats.reinforced_columns, 0);
  EXPECT_EQ(stats.reinforced_inputs, 0);
  EXPECT_FLOAT_EQ(f.proximal_perm[0], 0.0f);
  EXPECT_FLOAT_EQ(f.proximal_perm[4], 0.17f);
}

