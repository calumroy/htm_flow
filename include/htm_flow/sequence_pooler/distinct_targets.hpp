#pragma once

#include <htm_flow/sequence_pooler/sequence_types.hpp>

#include <algorithm>
#include <random>
#include <utility>
#include <vector>

namespace sequence_pooler {

// Each learning cell can support a segment only once. Both callers supply
// distinct candidates. When updating in place, preserve live synapses.
inline void sample_distinct_targets(std::vector<std::pair<int, int>> candidates,
                                    const DistalSynapse* existing, DistalSynapse* output,
                                    int count, float permanence, std::size_t seed) {
  if (existing) {
    for (int i = 0; i < count; ++i) {
      const auto& s = existing[i];
      if (s.perm > 0) {
        const auto target = std::make_pair(s.target_col, s.target_cell);
        candidates.erase(std::remove(candidates.begin(), candidates.end(), target), candidates.end());
      }
    }
  }
  std::minstd_rand rng(seed);
  std::shuffle(candidates.begin(), candidates.end(), rng);
  for (int i = 0; i < count; ++i) {
    if (existing && existing[i].perm > 0) {
      // A separate proposal buffer uses -1 to skip this slot.
      if (output != existing) output[i] = {0, 0, -1.0f};
    } else if (candidates.empty()) {
      output[i] = {};
    } else {
      const auto [col, cell] = candidates.back();
      candidates.pop_back();
      output[i] = {col, cell, permanence};
    }
  }
}

}  // namespace sequence_pooler
