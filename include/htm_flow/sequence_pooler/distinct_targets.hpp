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

// Thresholds are set for a full segment. A segment with distinct targets can
// hold fewer synapses, so it needs the same share of the synapses it has.
inline bool exceeds_threshold(int active, const DistalSynapse* segment, int count,
                              int threshold, bool distinct_targets) {
  if (!distinct_targets) return active > threshold;
  const auto live = std::count_if(segment, segment + count,
                                  [](const DistalSynapse& s) { return s.perm > 0.0f; });
  return active * count > threshold * live;
}

}  // namespace sequence_pooler
