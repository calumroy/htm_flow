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

TEST_F(ContextAllocation, ReusesRelatedCellWithoutReplacingItsSegment) {
  // 1. Give each cell a different predecessor.
  // 2. Repeat the second predecessor with different learning cells.
  // Pass: cell 1 uses its free segment. Once full, it cannot take another.
  present({1}, 0, 0);
  synapses[0] = {1, 0, 0.3f};
  present({2, 3}, 1, 0);
  synapses[4] = {2, 0, 0.3f};
  synapses[5] = {3, 0, 0.3f};
  present({2, 3}, 1, 1);
  present({2, 3}, 1, 0);  // Both exact targets match again.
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
