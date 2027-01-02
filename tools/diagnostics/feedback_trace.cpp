// Compare the same HTM layers with and without a delayed active-cell input.
// No sequence identity, position, boundary or expected outcome reaches a layer.
#include <htm_flow/htm_layer.hpp>
#include <algorithm>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bits = std::vector<int>;

// Reserve one distinct slot for every upper cell, even in the silent control.
// Spreading the forward positions avoids confining all sensory bits to one end.
Bits combine(const Bits& forward, const Bits& upper, bool send, bool interleave) {
  if (!interleave) {
    Bits input = forward;
    if (send) input.insert(input.end(), upper.begin(), upper.end());
    else input.resize(input.size() + upper.size(), 0);
    return input;
  }
  Bits input(forward.size() + upper.size());
  std::size_t f = 0, u = 0;
  for (std::size_t j = 0; j < input.size(); ++j) {
    if (f < forward.size() && j == f * input.size() / forward.size()) {
      input[j] = forward[f++];
    } else {
      input[j] = send ? upper[u] : 0;
      ++u;
    }
  }
  return input;
}

// The filtered control uses only the two previous active masks. A column
// with all cells active represents uncertainty, even if the burst persists.
Bits persistent_cells(const Bits& latest, const Bits& older, int width) {
  Bits result(latest.size());
  for (std::size_t base = 0; base < latest.size(); base += width) {
    int a = 0, b = 0;
    for (int j = 0; j < width; ++j) {
      a += latest[base+j];
      b += older[base+j];
    }
    if (a == width || b == width) continue;
    for (int j = 0; j < width; ++j)
      result[base+j] = latest[base+j] && older[base+j];
  }
  return result;
}

class Stack {
  std::vector<std::unique_ptr<htm_flow::HTMLayer>> layers;
  std::vector<Bits> outputs, older;
  int links;
  bool reserve, interleave, persistent;

 public:
  Stack(int bits, int columns, int winners, int seed, int depth, bool pool,
        int feedback, bool spread, bool filter = false)
      : links(feedback), reserve(feedback >= 0), interleave(spread), persistent(filter) {
    for (int i = 0; i < depth; ++i) {
      htm_flow::HTMLayerConfig c;
      c.num_column_rows = c.num_input_rows = c.pot_height = c.inhibition_height = 1;
      c.num_column_cols = c.inhibition_width = columns;
      c.cells_per_column = 4;
      const int cells = columns * c.cells_per_column;
      const int forward = i ? cells : bits;
      c.num_input_cols = c.pot_width = forward + (reserve && i+1 < depth ? cells : 0);
      c.desired_local_activity = c.max_synapses_per_segment = winners;
      c.max_segments_per_cell = 6;
      c.activation_threshold = c.min_num_syn_threshold = winners / 2;
      c.use_learning_context = c.unique_sequence_targets = true;
      c.temp_enabled = i > 0 && pool;
      c.temp_spatial_permanence_inc = .12f;
      c.temp_prev_predict_proximal_scale = .5f;
      c.random_seed = seed + i;
      layers.push_back(std::make_unique<htm_flow::HTMLayer>(c));
      outputs.emplace_back(cells, 0);
      if (persistent) older.emplace_back(cells, 0);
    }
  }

  void step(const Bits& sensory, bool enabled = true) {
    // Bottom-up order is essential. The next layer has not stepped yet,
    // so its output is still from t-1. The previous layer already holds t.
    for (int i = 0; i < int(layers.size()); ++i) {
      const auto& forward = i == 0 ? sensory : outputs[i-1];
      auto& layer = *layers[i];
      if (reserve && i+1 < int(layers.size())) {
        const auto& upper = outputs[i+1];
        if (enabled && persistent && i < links) {
          auto held = persistent_cells(upper, older[i+1], layers[i+1]->config().cells_per_column);
          layer.set_input(combine(forward, held, true, interleave));
        } else {
          layer.set_input(combine(forward, upper, enabled && i < links, interleave));
        }
      } else {
        layer.set_input(forward);
      }
      layer.step();
      if (persistent) older[i].swap(outputs[i]);
      outputs[i] = layer.output();
    }
  }

  const htm_flow::HTMLayer& layer(int i) const { return *layers.at(i); }

  void write(int pass, int label, int pos, int token) const {
    for (int i = 0; i < int(layers.size()); ++i) {
      const auto& layer = *layers[i];
      const auto& burst = layer.burst_columns_time();
      const auto& pred = layer.predict_cells_time();
      const auto t = layer.timestep();
      std::cout << pass << ' ' << label << ' ' << pos << ' ' << token << ' ' << i+1;
      for (int col = 0; col < layer.num_columns(); ++col) {
        int mask = 0, forecast = 0;
        for (int cell = 0; cell < layer.config().cells_per_column; ++cell) {
          const int index = col * layer.config().cells_per_column + cell;
          mask |= outputs[i][index] << cell;
          if (pred[2*index] == t || pred[2*index+1] == t) forecast |= 1 << cell;
        }
        if (mask || forecast)
          std::cout << ' ' << col << ',' << mask << ',' << forecast << ','
                    << (burst[2*col] == t || burst[2*col+1] == t);
      }
      std::cout << '\n';
    }
  }
};
// Inspect the inputs stored by the real layers. The expected indices are
// calculated independently of combine() for this integral width ratio.
void check_wiring() {
  if (persistent_cells({1,0,0,1,1,1,1,0}, {1,0,1,0,1,0,1,1}, 2) != Bits{1,0,0,0,0,0,0,0})
    throw std::runtime_error("Unexpected persistent activity");
  for (bool spread : {false, true}) for (int links : {0, 1, 2}) {
    Stack net(32, 32, 4, 901, 3, true, links, spread);
    std::vector<Bits> last(3, Bits(128));
    for (int t = 0; t < 6; ++t) {
      Bits sensory(32);
      for (int j = 0; j < 6; ++j) sensory[(t*7+j)%32] = 1;
      net.step(sensory, t != 2);
      for (int i = 0; i < 3; ++i) {
        const auto snap = net.layer(i).snapshot();
        const auto& forward = i ? last[i-1] : sensory;
        Bits expected;
        const int stride = i == 2 ? 0 : 128 / int(forward.size());
        for (int j = 0; j < int(forward.size()); ++j) {
          expected.push_back(forward[j]);
          if (spread) for (int k=0; k<stride; ++k)
            expected.push_back(t != 2 && i < links ? last[i+1][j*stride+k] : 0);
        }
        if (!spread && i < 2) for (int x : last[i+1])
          expected.push_back(t != 2 && i < links ? x : 0);
        if (!snap.input || *snap.input != expected || net.layer(i).timestep() != t+1)
          throw std::runtime_error("Unexpected layer input or delay");
        last[i] = net.layer(i).output();
        if (std::count(last[i].begin(), last[i].end(), 1) == 0)
          throw std::runtime_error("Empty activity makes wiring check inconclusive");
      }
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--check") {
    check_wiring();
    return 0;
  }
  const bool filter = argc == 12 && std::string(argv[11]) == "--persistent";
  const bool staged = argc == 12 && std::string(argv[11]) == "--staged";
  const bool spread = filter || staged || (argc == 12 && std::string(argv[11]) == "--interleave");
  if (argc != 11 && !spread) {
    std::cerr << "usage: htm_feedback_trace bits columns winners length patterns shared seed depth pooling links [--interleave|--persistent|--staged]\n"
                 "links: -1 unpadded, 0 silent, 1 layer 2 to 1, 2 also layer 3 to 2\n";
    return 2;
  }
  const int bits = std::stoi(argv[1]), columns = std::stoi(argv[2]), winners = std::stoi(argv[3]);
  const int length = std::stoi(argv[4]), patterns = std::stoi(argv[5]), shared = std::stoi(argv[6]);
  const int seed = std::stoi(argv[7]), depth = std::stoi(argv[8]), pool = std::stoi(argv[9]);
  const int links = std::stoi(argv[10]);
  if (bits < 8 || columns < winners || winners < 2 || length < 3 || patterns < 2 ||
      patterns % 2 || shared < 0 || shared > length-2 || depth < 2 || depth > 3 ||
      pool < 0 || pool > 1 || links < -1 || links >= depth) return 2;

  Stack net(bits, columns, winners, seed, depth, pool, links, spread, filter);
  std::mt19937 encode(seed), shuffle(seed+1);
  std::vector<Bits> tokens(patterns * length, Bits(bits));
  for (auto& token : tokens) {
    std::fill_n(token.begin(), bits/8, 1);
    std::shuffle(token.begin(), token.end(), encode);
  }
  Bits order(patterns);
  std::iota(order.begin(), order.end(), 0);
  for (int pass = 1; pass <= 220; ++pass) {
    if (pass == 201) {
      shuffle.seed(seed+2);
      std::iota(order.begin(), order.end(), 0);
    }
    std::shuffle(order.begin(), order.end(), shuffle);
    for (int id : order) {
      for (int pos = 0; pos < length; ++pos) {
        const int origin = (pos > 0 && pos <= shared) ? id - id%2 : id;
        const int token = origin*length + pos;
        // The warm-up is an experiment schedule, never a sequence boundary cue.
        net.step(tokens[token], !staged || pass > 100);
        if (pass >= 141) net.write(pass, id, pos, token);
      }
    }
    if (pass >= 141) std::cout.flush();
  }
}
