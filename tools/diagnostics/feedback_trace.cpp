// Compare the same HTM layers with and without a delayed active-cell input.
// No sequence identity, position, boundary or expected outcome reaches a layer.
#include <htm_flow/htm_layer.hpp>
#include "pool_replay.hpp"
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
  std::vector<trial::Pool> pools;
  std::vector<Bits> eligible;
  std::vector<trial::Bus> buses;
  std::vector<Bits> published;
  std::vector<trial::SuccessorGroups> groups;
  std::vector<trial::Confirmations> evidence;
  bool grouped, compete, learn;
  bool secondary, bus, veto, held, readout;
  bool shuffle = false, log_overlap = false;
  std::mt19937 scramble;
  std::vector<Bits> pooled;
  int links;
  bool reserve, interleave, persistent;

 public:
  Stack(int bits, int columns, int winners, int seed, int depth, bool pool,
        int feedback, const std::string& mode = "", float lower_rate_scale = 1)
      : grouped(mode == "--groups" || mode == "--groups-bus" || mode == "--groups-compete" ||
                mode == "--carry" || mode == "--carry-bus"), compete(mode == "--groups-compete"), learn(mode != "--carry" && mode != "--carry-bus"),
        secondary(mode == "--fields" || mode == "--readout" || mode == "--readout-bus"),
        bus(mode == "--carry-bus" || mode == "--groups-bus" || mode == "--bus" || mode == "--rank" || mode == "--scrambled" ||
            mode == "--held" || mode == "--scrambled-held" || mode == "--readout-bus"),
        veto(mode != "--rank"), held(mode == "--held" || mode == "--scrambled-held"),
        readout(mode == "--readout" || mode == "--readout-bus"),
        shuffle(mode == "--scrambled" || mode == "--scrambled-held"),
        log_overlap(mode == "--loss"), scramble(seed), links(feedback), reserve(feedback >= 0),
        interleave(mode == "--interleave" || mode == "--persistent" || mode == "--staged"),
        persistent(mode == "--persistent") {
    if ((grouped || secondary || bus || log_overlap) && (reserve || !pool))
      throw std::invalid_argument("Trial requires unpadded input and upper pooling");
    if (!mode.empty() && !grouped && !secondary && !bus && !interleave && !log_overlap)
      throw std::invalid_argument("Unknown feedback trial");
    for (int i = 0; i < depth; ++i) {
      auto c = trial::group_config(winners);
      if (i == 0) {
        c.sequence_permanence_inc *= lower_rate_scale;
        c.sequence_permanence_dec *= lower_rate_scale;
      }
      c.num_column_rows = c.num_input_rows = c.pot_height = c.inhibition_height = 1;
      c.num_column_cols = c.inhibition_width = columns;
      const int cells = columns * c.cells_per_column;
      const int forward = i ? cells : bits;
      c.num_input_cols = c.pot_width = forward + (reserve && i+1 < depth ? cells : 0);
      c.use_learning_context = c.unique_sequence_targets = true;
      c.temp_enabled = i > 0 && pool;
      c.temp_prev_predict_proximal_scale = .5f;
      c.random_seed = seed + i;
      layers.push_back(std::make_unique<htm_flow::HTMLayer>(c));
      outputs.emplace_back(cells, 0);
      if (grouped) {
        evidence.emplace_back();
        groups.emplace_back(i ? cells : 0, seed+i);
        pooled.emplace_back(cells, 0);
      }
      if (bus) {
        buses.emplace_back(i+1 < depth ? cells : 0);
        published.emplace_back(cells, 0);
      }
      if (secondary) {
        eligible.emplace_back(cells, 0);
        if (readout) pooled.emplace_back(cells, 0);
        pools.emplace_back(i ? cells : 0);
      }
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
      Bits matches;
      if (grouped && i) {
        auto scores = groups[i].match(evidence[i-1], layer.config(), learn);
        if (compete) matches.swap(scores);
      } else if (readout && i) {
        Bits carry(outputs[i].size());
        pools[i].overlap(layer.config(), pooled[i], eligible[i-1], &carry);
        pooled[i].swap(carry);
      } else if (secondary && i) {
        matches = pools[i].overlap(layer.config(), eligible[i], eligible[i-1]);
      }
      const bool receive = bus && i+1 < int(layers.size());
      Bits support;
      if (receive) support = buses[i].read(published[i+1], layer.config().connect_permanence, veto);
      if (!matches.empty() || receive) layer.step_with_evidence(matches, support);
      else layer.step();
      if (persistent) older[i].swap(outputs[i]);
      if (grouped) {
        auto current = layer.output();
        evidence[i].update(layer, current, outputs[i]);
        outputs[i].swap(current);
        if (i) {
          pooled[i] = groups[i].finish(evidence[i], layer.config().desired_local_activity,
                                       compete ? &outputs[i] : nullptr);
          if (bus) published[i] = pooled[i];
        }
      } else if (bus && i) {
        const auto& bursts = layer.burst_columns_time();
        const int t = layer.timestep();
        // Only previously and currently active bits qualify in held mode.
        Bits current = layer.output();
        for (int j = 0; j < int(current.size()); ++j) {
          const int b = 2 * (j / layer.config().cells_per_column);
          published[i][j] = current[j] && bursts[b] != t && bursts[b+1] != t &&
            (!held || (outputs[i][j] && bursts[b] != t-1 && bursts[b+1] != t-1));
        }
        if (shuffle) std::shuffle(published[i].begin(), published[i].end(), scramble);
        outputs[i].swap(current);
      } else outputs[i] = layer.output();
      if (receive) buses[i].observe(layer, outputs[i], published[i+1]);
      if (secondary) trial::confirm(layer, outputs[i], eligible[i]);
      if (readout && i) {
        // Separate output. Never insert these bits into the actual winners.
        for (int j = 0; j < int(pooled[i].size()); ++j)
          pooled[i][j] |= eligible[i][j];
        if (bus) published[i] = pooled[i];
      }
    }
  }

  const htm_flow::HTMLayer& layer(int i) const { return *layers.at(i); }

  // Keep forecast-time evidence separate from the labelled activity trace.
  // The growth timestamp is written after prediction. Even a partial refresh
  // invalidates history for future uses of the slot in the conservative audit.
  void write_segments(std::ostream& out) const {
    const auto& layer = *layers.front();
    const auto& synapses = layer.prediction_synapse_bits();
    const auto& updates = layer.sequence_segments_time();
    const int words = (layer.config().max_synapses_per_segment + 63) / 64;
    const auto& pred = layer.predict_cells_time();
    const int t = layer.timestep();
    out << t;
    for (int i = 0; i < int(updates.size()); ++i) {
      const int cell = i / layer.config().max_segments_per_cell;
      if (pred[2*cell] == t || pred[2*cell+1] == t) {
        const auto bits = synapses.begin() + i*words;
        if (std::any_of(bits, bits+words, [](auto w) { return w != 0; })) {
          out << ' ' << i;
          for (int w = 0; w < words; ++w) out << ',' << bits[w];
        }
      }
      if (updates[i] == t) out << " !" << i;
    }
    out << '\n';
  }

  void write(int pass, int label, int pos, int token) const {
    for (int i = 0; i < int(layers.size()); ++i) {
      const auto& layer = *layers[i];
      const auto& burst = layer.burst_columns_time();
      const auto& pred = layer.predict_cells_time();
      const auto t = layer.timestep();
      if (log_overlap && i && pos && pass > 200) {
        std::cerr << pass << ' ' << label << ' ' << pos << ' ' << i+1;
        for (float score : layer.overlap_scores()) std::cerr << ' ' << int(score);
        std::cerr << '\n';
      }
      if ((readout || (grouped && !compete)) && i) {
        std::cerr << pass << ' ' << label << ' ' << pos << ' ' << i+1;
        for (int cell : trial::indices(pooled[i])) std::cerr << ' ' << cell;
        std::cerr << '\n';
      }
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
    Stack net(32, 32, 4, 901, 3, true, links, spread ? "--interleave" : "");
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

// Check local learning and evidence timing independently of the stream scores.
void check_distal() {
  using namespace sequence_pooler;
  PredictCellsCalculator predictor({2, 2, 1, 1, .2f, 0});
  std::vector<DistalSynapse> synapses(4, DistalSynapse{0, 0, 1.f});
  synapses[3].perm = 0;
  Bits active(8, -1);
  active[0] = 1;
  predictor.calculate_predict_cells(1, active, synapses, {1, 2, -1, 10});
  const auto& best = predictor.get_current_best_segments();
  if (best != Bits{-1, 0, -1, -1})
    throw std::runtime_error("Distal votes promoted an unsupported cell or failed to select the best match");
  const auto& bits = predictor.get_current_active_segment_syn_bits();
  if (bits[0] || !bits[1] || bits[2] || bits[3])
    throw std::runtime_error("Suppressed synapses received learning credit");
  active[0] = 2;
  predictor.calculate_predict_cells(2, active, synapses, {0, 0, 0, 0});
  if (best != Bits{0, 0, 0, -1}) throw std::runtime_error("Silent bus changed a prediction");

  trial::Pool pool(2);
  htm_flow::HTMLayerConfig cfg;
  cfg.cells_per_column = 2;
  cfg.temp_spatial_permanence_inc = .12f;
  for (int n = 0; n < 4; ++n) {
    const auto matches = pool.overlap(cfg, {1, 0}, {1, 1, 1, 0});
    if (matches[0] != (n == 3 ? 3 : 0)) throw std::runtime_error("Premature field credit");
  }
  if (pool.overlap(cfg, {1, 0}, {0, 0, 0, 1})[0] ||
      pool.overlap(cfg, {0, 1}, {1, 1, 1, 0})[0])
    throw std::runtime_error("Field matched unrelated inputs or a different cell");

  Stack control(32, 32, 4, 903, 3, true, -1);
  Stack distal(32, 32, 4, 903, 3, true, -1, "--bus");
  for (int t = 0; t < 60; ++t) {
    Bits sensory(32);
    for (int j = 0; j < 5; ++j) sensory[((t%5)*6+j)%32] = 1;
    control.step(sensory);
    distal.step(sensory);
    if (distal.layer(0).active_column_indices() != control.layer(0).active_column_indices())
      throw std::runtime_error("Distal input changed sensory winners");
    for (int i = 0; i < 3; ++i) {
      const auto state = distal.layer(i).snapshot();
      if (!state.input || *state.input != (i ? distal.layer(i-1).output() : sensory))
        throw std::runtime_error("Bus used a forward input slot");
    }
  }
}

void check_evidence() {
  trial::Transition layer(2);
  trial::SegmentEvidence segment(8, 2);
  trial::Transition entry(2);
  auto check = [&](Bits ids, bool hit, bool accepted, Bits growth = {}) {
    segment.record(ids, growth);
    entry.advance({1,0}, {0,1}, {0,0});
    entry.advance({0,int(hit)}, {0,0}, {0,0});
    auto got = segment.filter(entry, .12f);
    if (got.ids != (accepted ? Bits{4} : Bits{}) || got.cells[4] != int(accepted))
      throw std::runtime_error("Incorrect segment credit");
  };
  check({8}, true, false);
  check({9}, false, false);
  check({8,9}, true, true);
  check({8,9}, true, true, {8});
  check({8}, true, false);
  check({9}, true, true);
  const auto cfg = trial::group_config(2);
  trial::ContextEvidence context(8);
  trial::Transition observation(2);
  auto test_context = [&](int source, bool present, bool accept) {
    observation.advance({source, 0}, {0, 1}, {0, 0});
    observation.advance({0, int(present)}, {0, 0}, {0, 0});
    auto result = context.filter(observation, cfg);
    if ((!result.ids.empty()) != accept || result.cells[4] != int(accept))
      throw std::runtime_error("Incorrect contextual credit");
  };
  test_context(1, true, false);
  test_context(2, false, false);
  test_context(1, true, true);
  test_context(2, true, false);
  trial::CellEvidence cells(8);
  layer.advance({1,0}, {1,1}, {0,0});
  layer.advance({1,1}, {0,0}, {0,0});
  if (layer.fresh.ids != Bits{4} || !cells.filter(layer, .12f).ids.empty())
    throw std::runtime_error("Self-confirmation or continued win");
  layer.advance({1,0}, {0,1}, {0,0});
  layer.advance({1,0}, {0,1}, {0,0});
  if (layer.failed != Bits{4}) throw std::runtime_error("Lost false prediction");
  cells.filter(layer, .12f);
  layer.advance({1,1}, {0,0}, {0,0});
  if (!cells.filter(layer, .12f).ids.empty()) throw std::runtime_error("Ignored error");
  layer.advance({1,0}, {0,1}, {0,0});
  layer.advance({1,1}, {0,0}, {0,0});
  if (cells.filter(layer, .12f).ids != Bits{4}) throw std::runtime_error("No recovery");
  layer.advance({1,0}, {0,1}, {0,0});
  layer.advance({1,15}, {0,0}, {0,1});
  if (!layer.fresh.ids.empty() || layer.missed != 1) throw std::runtime_error("Burst got credit");
}

void check_groups() {
  htm_flow::HTMLayerConfig cfg;
  cfg.cells_per_column = 2;
  cfg.max_segments_per_cell = 2;
  cfg.max_synapses_per_segment = 3;
  cfg.temp_spatial_permanence_inc = .12f;
  cfg.activation_threshold = 2;
  trial::SuccessorGroups bank(4, 42);
  const trial::Confirmations seed{{1,0,0,0}, {0}, 0};
  const trial::Confirmations empty{{0,0,0,0}, {}, 0};
  const trial::Confirmations a{{1,1,1,0,0,0}, {0,1,2}, 0};
  const trial::Confirmations b{{0,0,0,1,1,1}, {3,4,5}, 0};
  auto observe = [&](const trial::Confirmations& input, bool expected) {
    bank.finish(seed, 1);
    const auto scores = bank.match(input, cfg, true);
    if ((scores[0] > 0) != expected || scores[1] != 0 ||
        bank.finish(empty, 1)[0] != int(expected))
      throw std::runtime_error("Incorrect group support");
  };
  // Read-only matches cannot create a group, even after repeated exposure.
  for (int i = 0; i < 5; ++i) {
    bank.finish(seed, 1);
    if (bank.match(a, cfg, true, false)[0]) throw std::runtime_error("Unexpected learning");
  }
  for (int i = 0; i < 3; ++i) {
    observe(a, false);
    observe(b, false);
  }
  // Training on the second group must preserve the first.
  bank.finish(seed, 1);
  if (!bank.match(a, cfg, true, false)[0]) throw std::runtime_error("Lost read-only match");
  observe(a, true);
  observe(b, true);
  auto ambiguous = a;
  ambiguous.errors = 1;
  observe(ambiguous, false);
  observe(empty, false);
  if (bank.match(a, cfg, true)[0]) throw std::runtime_error("Expired group returned without a cue");
  if (trial::indices(bank.finish(a, 1)).size() != 1)
    throw std::runtime_error("Pool exceeded the winner budget");
}

} // namespace

int main(int argc, char** argv) try {
  if (argc == 7 && std::string(argv[1]) == "--input-trace") {
    const int bits = std::stoi(argv[2]), columns = std::stoi(argv[3]);
    const int winners = std::stoi(argv[4]), seed = std::stoi(argv[5]), pool = std::stoi(argv[6]);
    if (bits < 1 || winners < 2 || columns < winners || pool < 0 || pool > 1) return 2;
    Stack net(bits, columns, winners, seed, 2, pool, -1);
    Bits input(bits);
    int step = 0;
    std::string row;
    while (std::getline(std::cin, row)) {
      if (row.size() != input.size() || row.find_first_not_of("01") != std::string::npos)
        throw std::invalid_argument("Expected one fixed-width binary input per line");
      std::transform(row.begin(), row.end(), input.begin(), [](char bit) { return bit - '0'; });
      net.step(input);
      net.write(0, 0, ++step, 0);
    }
    return step > 0 ? 0 : 2;
  }
  if (argc == 5 && std::string(argv[1]) == "--segment-replay")
    return trial::replay(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), true);
  if (argc == 5 && std::string(argv[1]) == "--replay")
    return trial::replay(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
  if (argc == 2 && std::string(argv[1]) == "--check") {
    check_wiring();
    check_distal();
    check_groups();
    check_evidence();
    return 0;
  }
  float lower_rate_scale = 1;
  if (argc == 15 && std::string(argv[12]) == "--segments" &&
      std::string(argv[13]) == "--lower-rate-scale") {
    std::size_t used = 0;
    const std::string value = argv[14];
    lower_rate_scale = std::stof(value, &used);
    if (used != value.size() || !(lower_rate_scale > 0 && lower_rate_scale <= 1))
      throw std::invalid_argument("Lower rate scale must be in (0, 1]");
    argc -= 2;
  }
  const bool segments = argc == 13 && std::string(argv[12]) == "--segments";
  const std::string mode = argc == 12 || segments ? argv[11] : "";
  const bool staged = mode == "--staged";
  const bool mixed = mode == "--mixed-trace" || mode == "--mixed-training";
  const bool trace = mixed || mode == "--ordered-trace";
  if (argc != 11 && argc != 12 && !(segments && trace)) {
    std::cerr << "usage: htm_feedback_trace bits columns winners length patterns shared seed depth pooling links [--interleave|--persistent|--staged]\n"
                 "Unpadded trials (pooling 1, links -1): --fields, --rank, --bus, --held, --readout, --readout-bus, --scrambled, --scrambled-held, --loss, --groups, --carry, --groups-compete, --groups-bus, --carry-bus\n"
                 "Full activity traces: --ordered-trace, --mixed-trace, --mixed-training [--segments [--lower-rate-scale FACTOR]]\n"
                 "External inputs: --input-trace bits columns winners seed pooling < binary_rows\n"
                 "Replay: htm_feedback_trace --replay columns winners seed < masks\n"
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

  Stack net(bits, columns, winners, seed, depth, pool, links, trace ? "" : mode, lower_rate_scale);
  std::mt19937 encode(seed), shuffle(seed+1);
  std::vector<Bits> tokens(patterns * length, Bits(bits));
  for (auto& token : tokens) {
    std::fill_n(token.begin(), bits/8, 1);
    std::shuffle(token.begin(), token.end(), encode);
  }
  Bits order(patterns);
  std::iota(order.begin(), order.end(), 0);
  // Mixed trials shuffle all presentations together within each window.
  // Keep the original number of exposures to each pattern.
  Bits block;
  for (int pass = 1; pass <= 220; ++pass) {
    if (pass == 201) {
      shuffle.seed(seed+2);
      std::iota(order.begin(), order.end(), 0);
    }
    if (mixed && (pass <= 200 || mode != "--mixed-training")) {
      if (pass == 1 || pass == 201) {
        block.resize(patterns * (pass == 1 ? 200 : 20));
        for (int k = 0; k < int(block.size()); ++k) block[k] = k % patterns;
        std::shuffle(block.begin(), block.end(), shuffle);
      }
      std::copy_n(block.begin() + ((pass-1) % 200)*patterns, patterns, order.begin());
    } else std::shuffle(order.begin(), order.end(), shuffle);
    for (int id : order) {
      for (int pos = 0; pos < length; ++pos) {
        const int origin = (pos > 0 && pos <= shared) ? id - id%2 : id;
        const int token = origin*length + pos;
        // The warm-up is an experiment schedule, never a sequence boundary cue.
        net.step(tokens[token], !staged || pass > 100);
        if (segments) net.write_segments(std::cerr);
        if (trace || pass >= 141) net.write(pass, id, pos, token);
      }
    }
    if (pass >= 141) std::cout.flush();
  }
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 2;
}
