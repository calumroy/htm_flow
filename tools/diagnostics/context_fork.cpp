// Controlled sequence-memory test. Run the full two-layer tests separately.
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include <htm_flow/sequence_pooler/active_cells.hpp>
#include <htm_flow/sequence_pooler/predict_cells.hpp>
#include <htm_flow/sequence_pooler/sequence_learning.hpp>

namespace {
using namespace sequence_pooler;
using Pattern = std::vector<int>;

bool run(int w, bool branch) {
  constexpr int n = 64, cells = 4, segments = 6;
  std::mt19937 rng(7283);
  Pattern columns(n);
  std::iota(columns.begin(), columns.end(), 0);
  std::shuffle(columns.begin(), columns.end(), rng);
  const auto sample = [&](int offset) {
    return Pattern(columns.begin() + offset, columns.begin() + offset + w);
  };
  const auto prefix = sample(0), shared = sample(w);
  const auto end = sample(2*w), alt = sample(3*w);
  auto other = prefix;
  other.front() = columns[4*w];

  ActiveCellsCalculator a({n, cells, segments, w, w/2, .3f, .2f, true, true});
  PredictCellsCalculator p({n, cells, segments, w, .2f, w/2});
  SequenceLearningCalculator l({n, cells, segments, w, .2f, .06f, .04f});
  std::vector<DistalSynapse> s(n * cells * segments * w);
  // Give both prefixes the same initial cell for their common features.
  // These connections point back from the prefix to either preceding ending.
  // Neither the shared input nor its continuations have preloaded connections.
  for (auto col : columns) {
    if (std::find(prefix.begin(), prefix.end(), col) == prefix.end() && col != other.front()) continue;
    const int base = col * cells * segments * w;
    for (int j = 0; j < w; ++j) {
      s[base+j] = {end[j], 0, 1.0f};
      s[base+w+j] = {alt[j], 0, 1.0f};
    }
  }

  int t = 0;
  auto step = [&](const Pattern& input) {
    a.calculate_active_cells(++t, input, p.get_predict_cells_time(), p.get_active_segs_time(), s);
    p.calculate_predict_cells(t, a.get_learn_cells_time(), s);
    l.calculate_sequence_learning(t, a.get_active_cells_time(), a.get_learn_cells_time(),
        p.get_prev_active_segment_syn_bits(), p.get_current_best_segments(),
        p.get_current_active_segment_syn_bits(), p.synapse_words_per_segment(), s,
        a.get_seg_ind_update_active(), a.get_seg_active_syn_active(),
        a.get_seg_ind_new_syn_active(), a.get_seg_new_syn_active(),
        p.get_seg_ind_update_mutable(), p.get_seg_active_syn_mutable());
  };
  auto count = [&](const Pattern& target) {
    int hits = 0;
    for (int col : target) {
      auto start = p.get_predict_cells_time().begin() + col * cells * 2;
      auto stop = start + cells * 2;
      hits += std::find(start, stop, t) != stop;
    }
    return hits;
  };

  int original = 0, alternative = 0, wrong = 0, merged = 0;
  for (int pass = 0; pass < 220; ++pass) {
    std::vector<std::pair<int,int>> first;
    Pattern order{0,1};
    std::shuffle(order.begin(), order.end(), rng);
    for (int id : order) {
      const bool changed = id && pass >= 50;
      step(changed ? other : prefix);
      step(shared);
      if (id == order.front()) first = a.get_current_learn_cells_list();
      const bool second = changed && branch;
      if (pass >= 200) {
        merged += id != order.front() && first == a.get_current_learn_cells_list();
        (id ? alternative : original) += count(second ? alt : end);
        wrong += count(second ? end : alt);
      }
      step(second ? alt : end);
    }
  }
  std::cout << w << ' ' << branch << ' ' << original << ' ' << alternative << ' '
            << wrong << ' ' << merged << std::endl;
  return original == 20*w && alternative == 20*w && wrong == 0;
}
}  // namespace

int main() {
  std::cout << "width different_endings original_hits alternate_hits wrong_ending identical_pairs\n";
  bool passed = true;
  for (int w : {3,5,9})
    for (bool branch : {true,false}) passed &= run(w, branch);
  return passed ? 0 : 1;
}
