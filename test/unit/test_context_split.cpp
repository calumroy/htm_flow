#include <gtest/gtest.h>
#include <htm_flow/sequence_pooler/predict_cells.hpp>
#include <htm_flow/sequence_pooler/active_cells.hpp>

namespace {

// Two overlapping contexts predict column zero through the same segment.
// Column five then either wins or loses. No outcome is known at selection.
class ContextSplitTest : public ::testing::Test {
protected:
  sequence_pooler::ActiveCellsCalculator calc{{7, 2, 1, 4, 1, .3f, .2f, true, true}};
  std::vector<sequence_pooler::DistalSynapse> synapses =
      std::vector<sequence_pooler::DistalSynapse>(56);
  int time = 0;

  void step(const std::vector<int>& winners, const std::vector<int>& predictions) {
    std::vector<int> predicted(28, -1), fired(14, -1);
    for (int col : predictions) {
      predicted[4 * col] = time;
      fired[2 * col] = time;
    }
    ++time;
    calc.calculate_active_cells(time, winners, predicted, fired, synapses);
  }

  void SetUp() override {
    step({1, 2, 3}, {});
    step({0}, {});
    for (int i = 0; i < 4; ++i) synapses[i] = {i + 1, 0, .8f};
    synapses[40] = {0, 0, .8f};
  }

  int trial(int cue, int outcome) {
    step({1, 2, cue}, {1, 2, cue});
    step({0}, {0});
    const auto& learning = calc.get_current_learn_cells_list();
    EXPECT_EQ(learning.size(), 1u);
    const int selected = learning.at(0).second;
    step({outcome}, {5});
    return selected;
  }
};

TEST_F(ContextSplitTest, SeparateOnlyAfterAnErrorAndKeepOriginal) {
  EXPECT_EQ(trial(3, 5), 0);
  EXPECT_EQ(trial(4, 6), 0);
#ifdef HTM_FLOW_CONTEXT_SPLIT
  EXPECT_EQ(trial(4, 6), 1);
#else
  EXPECT_EQ(trial(4, 6), 0);
#endif
  EXPECT_EQ(trial(3, 5), 0);
}

TEST_F(ContextSplitTest, IdenticalCuesDoNotJustifyASplit) {
  EXPECT_EQ(trial(3, 5), 0);
  EXPECT_EQ(trial(3, 6), 0);
  EXPECT_EQ(trial(3, 5), 0);
}

TEST_F(ContextSplitTest, OccupiedCellIsNeverBorrowed) {
  synapses[4] = {2, 0, .1f};
  EXPECT_EQ(trial(3, 5), 0);
  EXPECT_EQ(trial(4, 6), 0);
  EXPECT_EQ(trial(4, 6), 0);
}

TEST_F(ContextSplitTest, IgnoreErrorsWithoutAnOutgoingConnection) {
  synapses[40].perm = 0;
  EXPECT_EQ(trial(3, 5), 0);
  EXPECT_EQ(trial(4, 6), 0);
  EXPECT_EQ(trial(4, 6), 0);
}
TEST_F(ContextSplitTest, PredictOriginalContinuationAfterInterveningBranch) {
  trial(3, 5);
  trial(4, 6);
  // Supply both outgoing connections to isolate routing from synapse growth.
  synapses[48] = {0, 1, .8f};
  sequence_pooler::PredictCellsCalculator predict({7, 2, 1, 4, .2f, 0});
  const auto check = [&](int cue, int expected) {
    step({1, 2, cue}, {1, 2, cue});
    step({0}, {0});
    predict.calculate_predict_cells(time, calc.get_learn_cells_time(), synapses);
    const auto& fired = predict.get_active_segs_time();
    EXPECT_EQ(fired[expected * 2], time);
    EXPECT_NE(fired[(expected == 5 ? 6 : 5) * 2], time);
    step({expected}, {expected});
  };
#ifdef HTM_FLOW_CONTEXT_SPLIT
  check(4, 6);
#else
  check(4, 5);
#endif
  check(3, 5);
}
}  // namespace
