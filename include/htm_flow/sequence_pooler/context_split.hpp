#pragma once
#include <htm_flow/sequence_pooler/sequence_types.hpp>
#include <vector>

namespace sequence_pooler {
// Bounded per-cell evidence. Each cell tracks one incoming segment and
// one downstream column whose prediction it helped cause.
class ContextSplit {
  struct Evidence {
    int segment = -1, witness = -1, alternate = -1;
    std::vector<int> positive, negative;
  };
  std::vector<Evidence> evidence_;
  std::vector<int> previous_;
public:
  void observe(int columns, int cells, int segments, int width, float threshold,
               const std::vector<int>& fired, int time, const std::vector<unsigned char>& winners,
               const std::vector<int>& learning, const std::vector<DistalSynapse>& synapses);
  void forget(int flat);
  int select(int flat, int segment, int spare, int cells, const std::vector<int>& context, int time);
};
}
