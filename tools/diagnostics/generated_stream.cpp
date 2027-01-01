#include "recognition.hpp"
// Direct column input. No spatial learning, proximal updates or resets.
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <htm_flow/sequence_pooler/active_cells.hpp>
#include <htm_flow/sequence_pooler/predict_cells.hpp>
#include <htm_flow/sequence_pooler/sequence_learning.hpp>
#include <htm_flow/temporal_pooler/temporal_pooler.hpp>
using namespace sequence_pooler;
using temporal_pooler::TemporalPoolerCalculator;

void run(int n, int w, int count, int seed, bool pool, int training = 20) {
  std::mt19937 rng(seed), encoding(seed + 1);
  std::vector<int> columns(n);
  std::iota(columns.begin(), columns.end(), 0);
  std::vector<std::vector<int>> alphabet;
  for (int i = 0; i < count * 3; ++i) {
    std::shuffle(columns.begin(), columns.end(), encoding);
    alphabet.emplace_back(columns.begin(), columns.begin() + w);
  }
  std::vector<std::vector<int>> patterns(count);
  for (auto& pattern : patterns) {
    int length = 4 + rng() % 10;
    while (length--) pattern.push_back(rng() % alphabet.size());
  }
  // Half the patterns share an interior path but have different endings.
  // The learner receives only the active column indices.
  for (int i = 1; i < count; i += 4) {
    patterns[i] = patterns[i-1];
    patterns[i].front() = (patterns[i].front() + 1) % alphabet.size();
    patterns[i].back() = (patterns[i].back() + 1) % alphabet.size();
  }
  const int width = std::min(w, 16), threshold = width / 2;
  ActiveCellsCalculator a({n,4,6,width,threshold,.3f,.2f,true,true});
  PredictCellsCalculator p({n,4,6,width,.2f,threshold});
  SequenceLearningCalculator l({n,4,6,width,.2f,.06f,.04f});
  TemporalPoolerCalculator tp({n,4,6,width,1,0,0,0,.1f,.01f,threshold,.3f,.2f,true});
  std::vector<DistalSynapse> s(n*4*6*width);
  int t = 0, hits = 0, predicted = 0, actual = 0, bursts = 0;
  Recognition recognition(n);
  for (int pass = 0; pass < training + 5; ++pass) {
    std::shuffle(patterns.begin(), patterns.end(), rng);
    for (const auto& pattern : patterns) for (int pos = 0; pos < int(pattern.size()); ++pos) {
      const int symbol = pattern[pos];
      const auto& input = alphabet[symbol];
      std::vector<int> forecast(n);
      if (pass >= training && pos) {
        actual += w;
        const auto& times = p.get_predict_cells_time();
        for (int c = 0; c < n; ++c) {
          auto start = times.begin() + c * 8;
          if (std::find(start, start+8, t) == start+8) continue;
          forecast[c] = 1;
          ++predicted;
          hits += std::find(input.begin(), input.end(), c) != input.end();
        }
      }
      a.calculate_active_cells(++t, input, p.get_predict_cells_time(), p.get_active_segs_time(), s);
      const auto& b = a.get_burst_cols_time();
      recognition.observe(input, std::accumulate(forecast.begin(), forecast.end(), 0),
          [&](int col) { return forecast[col]; },
          [&](int col) { return b[2*col] == t || b[2*col+1] == t; }, pass >= training && pos);
      if (pass >= training && pos) {
        bursts += std::count(b.begin(), b.end(), t);
      }
      p.calculate_predict_cells(t, a.get_learn_cells_time(), s);
      l.calculate_sequence_learning(t, a.get_active_cells_time(), a.get_learn_cells_time(),
          p.get_prev_active_segment_syn_bits(), p.get_current_best_segments(),
          p.get_current_active_segment_syn_bits(), p.synapse_words_per_segment(), s,
          a.get_seg_ind_update_active(), a.get_seg_active_syn_active(),
          a.get_seg_ind_new_syn_active(), a.get_seg_new_syn_active(),
          p.get_seg_ind_update_mutable(), p.get_seg_active_syn_mutable());
      if (pool) tp.update_distal(t, a.get_current_learn_cells_list(), a.get_learn_cells_time(),
          p.get_predict_cells_time(), a.get_active_cells_time(), p.get_active_segs_time(),
          a.get_burst_cols_time(), s, a.get_learn_segs_time());
    }
  }
  std::cout << n << ' ' << w << ' ' << count << ' ' << seed << ' ' << pool << ' '
            << hits << ' ' << predicted << ' ' << actual << ' ' << bursts << recognition << std::endl;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--long") {
    for (int count : {4, 12, 24}) for (bool pool : {false, true}) run(96, 8, count, 17013, pool, 120);
    return 0;
  }

  for (int seed : {7013, 8127, 9481}) for (int count : {4, 12, 24}) for (bool pool : {false,true}) {
    run(96, 8, count, seed, pool);
    run(192, 8, count, seed, pool);
    run(192, 16, count, seed, pool);
    run(384, 32, count, seed, pool);
  }
}
