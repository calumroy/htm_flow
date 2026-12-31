#pragma once

#include <htm_flow/sequence_pooler/sequence_types.hpp>

#include <algorithm>
#include <random>
#include <utility>
#include <vector>

namespace sequence_pooler {

// Fill the free slots of a segment with cells that it does not use yet.
// `candidates` must hold each cell once. Slots stay empty when they run out.
// A synapse with a positive permanence in `existing` keeps its slot.
// If `output` is a separate buffer, that slot gets -1, which means "no change".
inline void sample_distinct_targets(std::vector<std::pair<int, int>> candidates,
                                    const DistalSynapse* existing, DistalSynapse* output,
                                    int count, float permanence, std::size_t seed) {
  if (existing) {
    for (int i = 0; i < count; ++i) {
      if (existing[i].perm <= 0.0f) continue;
      const auto used = std::make_pair(existing[i].target_col, existing[i].target_cell);
      candidates.erase(std::remove(candidates.begin(), candidates.end(), used), candidates.end());
    }
  }
  std::minstd_rand rng(seed);
  std::shuffle(candidates.begin(), candidates.end(), rng);
  for (int i = 0; i < count; ++i) {
    if (existing && existing[i].perm > 0.0f) {
      if (output != existing) output[i] = {0, 0, -1.0f};
    } else if (candidates.empty()) {
      output[i] = {0, 0, 0.0f};
    } else {
      output[i] = {candidates.back().first, candidates.back().second, permanence};
      candidates.pop_back();
    }
  }
}

inline bool exceeds_threshold(int active, const DistalSynapse*, int, int threshold, bool) {
  return active > threshold;
}

}  // namespace sequence_pooler
