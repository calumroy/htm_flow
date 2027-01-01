// Reproduce the clean length-eight cases in pool_suite, varying only
// the number of shared tokens. No reset or label reaches either layer.
#include <htm_flow/htm_region.hpp>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Set = std::vector<int>;

int main(int argc, char** argv) {
  if (argc < 3 || argc > 5) return 2;
  const int shared = std::stoi(argv[1]), seed = std::stoi(argv[2]);
  const int train = argc > 3 ? std::stoi(argv[3]) : 200;
  const std::string mode = argc > 4 ? argv[4] : "random";
  const bool fixed = mode == "fixed";
  if (!fixed && mode != "random" && mode != "disjoint" && mode != "sparse") return 2;
  if (shared < 0 || shared > 6 || train < 1) return 2;
  htm_flow::HTMRegionConfig cfg;
  for (int i : {0,1}) {
    htm_flow::HTMLayerConfig c;
    c.num_column_rows = c.num_input_rows = c.pot_height = c.inhibition_height = 1;
    c.num_input_cols = c.pot_width = i ? 512 : 128;
    c.num_column_cols = c.inhibition_width = 128;
    c.desired_local_activity = c.max_synapses_per_segment = 8;
    c.cells_per_column = 4;
    c.max_segments_per_cell = 6;
    c.activation_threshold = c.min_num_syn_threshold = 4;
    c.use_learning_context = c.unique_sequence_targets = true;
    c.temp_enabled = false;
    c.random_seed = seed + i;
    cfg.layers.push_back(c);
  }
  htm_flow::HTMRegion net(cfg);
  std::mt19937 encode(seed), shuffle(seed+1);
  std::vector<Set> tokens(32, Set(128));
  if (mode == "disjoint") {
    Set bits(128);
    std::iota(bits.begin(), bits.end(), 0);
    std::shuffle(bits.begin(), bits.end(), encode);
    for (int j=0; j<128; ++j) tokens[j/4][bits[j]] = 1;
  } else {
    for (auto& x : tokens) {
      std::fill_n(x.begin(), mode == "sparse" ? 4 : 16, 1);
      std::shuffle(x.begin(), x.end(), encode);
    }
  }
  Set order{0,1,2,3};
  std::vector<Set> targets[2];
  for (int pass=1; pass<=train+20; ++pass) {
    if (pass == train+1) {
      shuffle.seed(seed+2);
      std::iota(order.begin(), order.end(), 0);
    }
    if (!fixed) std::shuffle(order.begin(), order.end(), shuffle);
    const bool score = pass > train;
    for (int id : order) for (int pos=0; pos<8; ++pos) {
      int origin = pos && pos <= shared ? id - id%2 : id;
      // Snapshot before learning, which can change the firing segment.
      if (score) for (int i : {0,1}) {
        targets[i].resize(512*6);
        for (int j=0; j<512*6; ++j) {
          auto& t = targets[i][j];
          t.clear();
          auto q = net.layer(i).query_distal(j/24,0,(j/6)%4,j%6);
          for (auto& s : q.synapses)
            if (s.connected) t.push_back(s.dst_column_x*4+s.dst_cell);
        }
      }
      net.set_input(tokens[origin*8+pos]);
      net.step();
      for (int i : {0,1}) {
        const auto& layer = net.layer(i);
        auto snap = layer.snapshot();
        const auto& burst = layer.burst_columns_time();
        std::cout << pass << ' ' << id << ' ' << pos << ' ' << i;
        for (int col=0; col<128; ++col) {
          auto m = snap.column_cell_masks[col];
          if (m.learning || m.predictive || m.active)
            std::cout << ' ' << col << ',' << m.active << ',' << m.learning << ',' << m.predictive
                      << ',' << (burst[2*col]==snap.timestep || burst[2*col+1]==snap.timestep);
        }
        if (score) {
          std::cout << " |";
          for (int col=0; col<128; ++col) {
            int best = 0;
            for (int j=col*24; j<(col+1)*24; ++j) {
              int support = 0;
              for (int t : targets[i][j])
                support += (snap.column_cell_masks[t/4].learning >> (t%4)) & 1;
              best = std::max(best,support);
            }
            if ((best > 4) != bool(snap.column_cell_masks[col].predictive))
              throw std::runtime_error("Prediction replay mismatch");
            if (best) std::cout << ' ' << col << ',' << best;
          }
        }
        std::cout << '\n';
      }
    }
    std::cout.flush();
  }
}
