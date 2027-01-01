#pragma once
#include <algorithm>
#include <ostream>
#include <vector>

// Both lists of columns and forecasts are unique. Keep all false predictions
// in precision, including a forecast for a previously active column that drops.
struct Recognition {
  std::vector<unsigned char> previous;
  int added = 0, found = 0, false_alarms = 0, new_bursts = 0, continued_bursts = 0;
  int transitions = 0, burst_free = 0;

  explicit Recognition(int columns) : previous(columns) {}

  template<class Predicted, class Bursting>
  void observe(const std::vector<int>& winners, int forecasts, Predicted predicted,
               Bursting bursting, bool score) {
    if (score) {
      ++transitions;
      false_alarms += forecasts;
      bool clean = true;
      for (int col : winners) {
        const bool hit = predicted(col), burst = bursting(col);
        false_alarms -= hit;
        clean &= !burst;
        if (previous[col]) {
          continued_bursts += burst;
        } else {
          ++added;
          found += hit;
          new_bursts += burst;
        }
      }
      burst_free += clean;
    }
    std::fill(previous.begin(), previous.end(), 0);
    for (int col : winners) previous[col] = 1;
  }

  friend std::ostream& operator<<(std::ostream& out, const Recognition& r) {
    return out << ' ' << r.added << ' ' << r.found << ' ' << r.false_alarms
               << ' ' << r.new_bursts << ' ' << r.continued_bursts
               << ' ' << r.transitions << ' ' << r.burst_free;
  }
};
