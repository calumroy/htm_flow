#include <gtest/gtest.h>
#include <htm_flow/sequence_pooler/distinct_targets.hpp>

using sequence_pooler::DistalSynapse;
using sequence_pooler::sample_distinct_targets;

TEST(DistinctTargets, ReplacingSegmentClearsUnusedSlots) {
  DistalSynapse segment[4] = {{8, 0, 1}, {8, 1, 1}, {8, 2, 1}, {8, 3, 1}};
  sample_distinct_targets({{2, 0}, {2, 1}}, nullptr, segment, 4, 0.3f, 42);
  EXPECT_EQ(segment[0].target_col, 2);
  EXPECT_EQ(segment[1].target_col, 2);
  EXPECT_NE(segment[0].target_cell, segment[1].target_cell);
  EXPECT_EQ(segment[2].perm, 0);
  EXPECT_EQ(segment[3].perm, 0);
}

TEST(DistinctTargets, BothPoolersKeepLiveTargetsWithoutRepeatingThem) {
  DistalSynapse segment[3] = {{}, {2, 1, 0.1f}, {}};
  DistalSynapse proposals[3];
  sample_distinct_targets({{2, 1}, {3, 2}}, segment, proposals, 3, 0.3f, 42);
  EXPECT_EQ(proposals[0].target_col, 3);
  EXPECT_EQ(proposals[1].perm, -1);
  EXPECT_EQ(proposals[2].perm, 0);
  sample_distinct_targets({{2, 1}, {3, 2}}, segment, segment, 3, 0.3f, 42);
  EXPECT_EQ(segment[0].target_col, 3);
  EXPECT_EQ(segment[1].perm, 0.1f);
  EXPECT_EQ(segment[2].perm, 0);
}
