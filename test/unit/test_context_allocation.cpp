#include <gtest/gtest.h>
#include <htm_flow/sequence_pooler/active_cells.hpp>

namespace {

using sequence_pooler::ActiveCellsCalculator;
using sequence_pooler::DistalSynapse;

class ContextAllocation : public ::testing::Test {
protected:
  // Column 0 has two cells with two segments each. No predictions are supplied.
  ActiveCellsCalculator calc{{4, 2, 2, 2, 1, 0.3f, 0.2f, true, true}};
  std::vector<DistalSynapse> synapses = std::vector<DistalSynapse>(32);
  const std::vector<int> none = std::vector<int>(16, -1);
  int time = 0;

  void present(std::vector<int> context, int cell, int segment) {
    calc.calculate_active_cells(++time, context, none, none, synapses);
    calc.calculate_active_cells(++time, {0}, none, none, synapses);
    const auto& learners = calc.get_current_learn_cells_list();
    ASSERT_EQ(learners.size(), 1u);
    ASSERT_EQ(learners.front(), std::make_pair(0, cell));
    EXPECT_EQ(calc.get_seg_ind_update_active()[cell], segment);
  }
};

TEST_F(ContextAllocation, UsesEmptySlotBeforePoolingSegment) {
  // Slot 0 has no sequence timestamp but contains a live pooling target.
  synapses[0] = {2, 0, 0.3f};
  present({1}, 0, 1);
}

TEST_F(ContextAllocation, CanStillAllocateWhenBothSlotsContainPoolingTargets) {
  synapses[0] = {2, 0, 0.3f};
  synapses[2] = {3, 0, 0.3f};
  present({1}, 0, 0);
}

TEST_F(ContextAllocation, RecentPoolingUseOutranksAStaleSequenceClaim) {
  present({1}, 0, 0);
  present({2}, 1, 0);
  synapses[0] = {1, 0, 0.3f};
  synapses[2] = {2, 0, 0.3f};
  auto fired = none;
  fired[1] = time;
  calc.calculate_active_cells(++time, {3}, none, fired, synapses);
  calc.calculate_active_cells(++time, {0}, none, fired, synapses);
  EXPECT_EQ(calc.get_seg_ind_update_active()[0], 0);
  EXPECT_EQ(calc.get_learn_segs_time()[1], -1);
}

TEST_F(ContextAllocation, RecentSequenceUseOutranksOldPoolingActivity) {
  present({1}, 0, 0);
  present({2}, 1, 0);
  synapses[0] = {1, 0, 0.3f};
  synapses[2] = {2, 0, 0.3f};
  auto fired = none;
  fired[0] = time;
  fired[1] = time - 1;
  calc.calculate_active_cells(++time, {3}, none, fired, synapses);
  calc.calculate_active_cells(++time, {0}, none, fired, synapses);
  EXPECT_EQ(calc.get_seg_ind_update_active()[0], 1);
  EXPECT_EQ(calc.get_learn_segs_time()[0], 2);
}

TEST_F(ContextAllocation, SameColumnsWithDifferentCellsDoNotEstablishContext) {
  present({1}, 0, 0);
  present({2, 3}, 1, 0);
  synapses[4] = {2, 0, 0.3f};
  synapses[5] = {3, 0, 0.3f};
  present({2, 3}, 0, 1);
}

TEST_F(ContextAllocation, PartialColumnOverlapDoesNotQualify) {
  // 1. Fill both cells, then repeat only one of two input columns.
  // Pass: use the normal least-used fallback, not the partial match.
  present({1}, 0, 0);
  present({2, 3}, 1, 0);
  synapses[4] = {2, 0, 0.3f};
  synapses[5] = {3, 0, 0.3f};
  present({2}, 0, 1);
}

TEST_F(ContextAllocation, UnusedCellComesBeforeRelatedCell) {
  // 1. Repeat the same input column with a different learning cell.
  // Pass: the second history gets its own cell while one is available.
  present({1}, 0, 0);
  synapses[0] = {1, 0, 0.3f};
  present({1}, 1, 0);
}

TEST_F(ContextAllocation, EmptySegmentDoesNotQualify) {
  // 1. Leave both learned segments empty, then present a new context.
  // Pass: the fallback picks cell 0, even if a dead target matches cell 1.
  present({1}, 0, 0);
  present({2}, 1, 0);
  synapses[4] = {3, 0, 0.0f};
  present({3}, 0, 1);
}

}  // namespace

TEST(ContextAllocationPressure, FullCellCanStillIdentifyAContext) {
  // Give both cells a sequence claim. The next burst has a partial
  // match on cell 1 only. Both slots are occupied, so reuse needs eviction.
  for (int columns : {64, 256}) {
    sequence_pooler::ActiveCellsCalculator calc({columns,2,1,4,3,0.3f,0.2f,true,true});
    std::vector<sequence_pooler::DistalSynapse> synapses(columns * 8);
    std::vector<int> none(columns * 4, -1);
    std::vector<int> inactive(columns * 2, -1);
    calc.calculate_active_cells(1, {5}, none, inactive, synapses);
    calc.calculate_active_cells(2, {0}, none, inactive, synapses);
    calc.calculate_active_cells(3, {6}, none, inactive, synapses);
    calc.calculate_active_cells(4, {0}, none, inactive, synapses);
    for (int j = 0; j < 4; ++j) synapses[4+j] = {j+1, 0, 0.3f};
    calc.calculate_active_cells(5, {1,2,3}, none, inactive, synapses);
    calc.calculate_active_cells(6, {0}, none, inactive, synapses);
    EXPECT_EQ(calc.get_current_active_cells_list().size(), 2u);
    EXPECT_EQ(calc.get_seg_ind_update_active()[1], 0);
    EXPECT_EQ(calc.get_learn_segs_time()[1], 6);
  }
}

TEST(ContextAllocationPressure, EmptyHistoryDoesNotConsumeOrReplaceASegment) {
  sequence_pooler::ActiveCellsCalculator calc({4,2,1,2,1,0.3f,0.2f,true,true});
  std::vector<sequence_pooler::DistalSynapse> synapses(16);
  std::vector<int> predictions(16, -1), segments(8, -1);
  calc.calculate_active_cells(1, {0}, predictions, segments, synapses);
  EXPECT_EQ(calc.get_current_learn_cells_list().size(), 1u);
  EXPECT_EQ(calc.get_learn_segs_time()[0], -1);
  calc.calculate_active_cells(2, {1}, predictions, segments, synapses);
  EXPECT_EQ(calc.get_learn_segs_time()[2], 2);
  calc.calculate_active_cells(3, {}, predictions, segments, synapses);
  calc.calculate_active_cells(4, {1}, predictions, segments, synapses);
  EXPECT_EQ(calc.get_learn_segs_time()[2], 2);
  EXPECT_EQ(calc.get_learn_segs_time()[3], -1);
  EXPECT_EQ(calc.get_seg_ind_update_active()[3], -1);
}
