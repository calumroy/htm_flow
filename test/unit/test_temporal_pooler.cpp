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

TEST(TemporalPooler, LearnOnlyObservedPersistenceFromConfirmedCells) {
  // Columns 0 and 1 were predicted and won. Column 2 won without a prediction.
  // Only cell 0 continues. Its segment must contain exactly the confirmed group.
  for (int columns : {8, 64}) {
    for (int scenario : {0, 1, 2, 3}) {
      TemporalPoolerCalculator::Config cfg{columns, 1, 1, 4, 1};
      cfg.unique_sequence_targets = true;
      cfg.seq_permanence_inc = 0.1f;
      cfg.new_syn_permanence = 0.3f;
      TemporalPoolerCalculator tp(cfg);
      std::vector<DistalSynapse> distal(columns * 4);
      std::vector<int> times(columns * 2, -1), predictions = times, bursts = times;
      std::vector<int> slots(columns, -1);
      times[0] = times[2] = times[4] = 2;
      predictions[0] = predictions[2] = 1;
      tp.update_distal(2, {{0,0}, {1,0}, {2,0}}, times, predictions, times, slots, bursts, distal);
      EXPECT_EQ(tp.last_distal_update_time(0, 0, 0), -1);
      int t = scenario == 1 ? 4 : 3;
      if (scenario == 2) bursts[0] = t;
      if (scenario != 3) times[1] = t;
      tp.update_distal(t, scenario == 3 ? std::vector<std::pair<int,int>>{} :
                       std::vector<std::pair<int,int>>{{0,0}}, times, predictions, times, slots, bursts, distal);
      std::set<int> targets;
      for (int i = 0; i < 4; ++i) if (distal[i].perm > 0) targets.insert(distal[i].target_col);
      EXPECT_EQ(targets, (scenario == 0 ? std::set<int>{0,1} : std::set<int>{}));
      EXPECT_EQ(tp.last_distal_update_time(1, 0, 0), -1);
    }
  }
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
    cfg.unique_sequence_targets = scenario != Legacy;
    TemporalPoolerCalculator tp(cfg);
    std::vector<DistalSynapse> synapses(3);
    synapses[0] = {scenario == Matching ? 1 : 2, 0, scenario == Weak ? 0.3f : 0.5f};
    const std::vector<int> unused(6, -1);
    if (scenario != Legacy) {
      tp.update_distal(1, {{0, 0}, {1, 0}}, {1,-1,1,-1,-1,-1}, {0,-1,0,-1,-1,-1},
                       {1,-1,1,-1,-1,-1}, {-1,-1,-1}, unused, synapses);
    }
    tp.update_distal(2, {{1, 0}}, {2,1,2,-1,-1,-1}, {1,-1,-1,-1,-1,-1},
                     {2,-1,2,-1,-1,-1}, {scenario == Unfired ? -1 : 1, -1, -1},
                     unused, synapses);
    EXPECT_EQ(synapses[0].target_col == 2, scenario == Protected);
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


TEST(TemporalPooler, OnlyNewConfirmedWinnersLearnTheNextInputOnce) {
  for (int columns : {8, 64}) {
    TemporalPoolerCalculator::Config cfg{columns, 1, 1, 4, 2};
    cfg.unique_sequence_targets = true;
    cfg.spatial_permanence_inc = 0.08f;
    cfg.prev_predict_proximal_scale = 0.5f;
    cfg.seq_permanence_inc = 0.1f;
    TemporalPoolerCalculator tp(cfg);
    std::vector<DistalSynapse> distal(columns * 4);
    std::vector<int> times(columns * 2, -1), predictions = times, bursts = times;
    std::vector<int> slots(columns, -1), patch(columns * 2);
    std::vector<uint8_t> winners(columns);
    std::vector<float> perm(columns * 2);
    // Columns 0, 1 and 2 were predicted. Only 0 is a new confirmed
    // winner. Column 1 continued, 2 burst and 3 only predicted.
    times[0] = times[2] = times[4] = 2;
    times[3] = 1;
    predictions[0] = predictions[2] = predictions[4] = 1;
    predictions[6] = 2;
    bursts[4] = 2;
    tp.update_distal(2, {{0,0}, {1,0}, {2,0}}, times, predictions, times, slots, bursts, distal);
    for (int col = 0; col < columns; ++col) patch[2 * col] = 1;
    for (int t : {3, 4}) {
      tp.update_distal(t, {}, times, predictions, times, slots, bursts, distal);
      auto stats = tp.update_proximal(t, patch, perm, &winners, &predictions);
      EXPECT_EQ(stats.reinforced_inputs, 0);
      EXPECT_FLOAT_EQ(perm[0], 0.0f);
    }
    // Repeat the confirmed entry. A new bit on the second occurrence
    // is still unproven. Replaying the same step must not double credit.
    times[0] = times[2] = times[4] = 5;
    times[3] = 4;
    predictions[0] = predictions[2] = predictions[4] = 4;
    predictions[6] = 5;
    bursts[4] = 5;
    tp.update_distal(5, {{0,0}, {1,0}, {2,0}}, times, predictions, times, slots, bursts, distal);
    patch[1] = 1;
    tp.update_distal(6, {}, times, predictions, times, slots, bursts, distal);
    for (int expected : {1, 0}) {
      auto stats = tp.update_proximal(6, patch, perm, &winners, &predictions);
      EXPECT_EQ(stats.reinforced_inputs, expected);
      EXPECT_FLOAT_EQ(perm[0], .04f);
      EXPECT_EQ(std::count(perm.begin(), perm.end(), 0.0f), columns * 2 - 1);
    }
  }
}

TEST(TemporalPooler, EvidenceIsLocalToCellAndInput) {
  TemporalPoolerCalculator::Config cfg{2, 2, 1, 4, 3};
  cfg.unique_sequence_targets = true;
  cfg.spatial_permanence_inc = .1f;
  cfg.prev_predict_proximal_scale = 1;
  cfg.seq_permanence_inc = .1f;
  TemporalPoolerCalculator tp(cfg);
  std::vector<DistalSynapse> distal(16);
  std::vector<int> slots(4, -1), bursts(4, -1);
  std::vector<uint8_t> winners{0, 1};
  std::vector<float> perm(6);
  int t = 2;
  auto show = [&](std::vector<int> cells, int bit) {
    std::vector<int> active(8, -1), predicted(8, -1), patch(6);
    std::vector<std::pair<int,int>> learned;
    for (int cell : cells) {
      active[2*cell] = t;
      predicted[2*cell] = t-1;
      learned.emplace_back(0, cell);
    }
    tp.update_distal(t, learned, active, predicted, active, slots, bursts, distal);
    tp.update_distal(t+1, {}, active, predicted, active, slots, bursts, distal);
    patch[bit] = 1;
    t += 2;
    return tp.update_proximal(t-1, patch, perm, &winners, &predicted).reinforced_inputs;
  };
  EXPECT_EQ(show({0}, 0), 0);
  EXPECT_EQ(show({1}, 0), 0);
  EXPECT_EQ(show({0}, 1), 0);
  EXPECT_EQ(show({0}, 0), 0);
  EXPECT_EQ(show({0,1}, 0), 1);
  EXPECT_FLOAT_EQ(perm[0], .1f);
  EXPECT_FLOAT_EQ(perm[1], 0);
}
