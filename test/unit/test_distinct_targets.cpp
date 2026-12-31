#include <gtest/gtest.h>

#include <htm_flow/sequence_pooler/distinct_targets.hpp>

#include <set>

using namespace sequence_pooler;

TEST(DistinctTargets, connects_to_each_cell_once_and_keeps_live_synapses) {
  // 1. Give a segment of four slots one live synapse to (1, 0).
  // 2. Offer three cells, including the one it already uses.
  // Pass: the live synapse stays, two new cells are added, one slot stays empty.
  DistalSynapse segment[4] = {{5, 0, 0.0f}, {1, 0, 0.7f}, {6, 0, 0.0f}, {7, 0, 0.0f}};
  sample_distinct_targets({{1, 0}, {2, 0}, {3, 1}}, segment, segment, 4, 0.3f, 1);
  EXPECT_EQ(segment[1].target_col, 1);
  EXPECT_FLOAT_EQ(segment[1].perm, 0.7f);
  std::multiset<int> targets;
  for (const auto& s : segment) {
    if (s.perm > 0.0f) targets.insert(s.target_col);
  }
  EXPECT_EQ(targets, (std::multiset<int>{1, 2, 3}));
}
