#pragma once
#include <taskflow/taskflow.hpp>

namespace htm_flow {
// The CPU layer stages wait for their graphs before returning. Reuse the
// workers across inputs and layers. Each invocation owns its task graph.
inline tf::Executor& layer_executor() {
  static tf::Executor workers;
  return workers;
}
}
