#pragma once

#include <string>
#include <vector>

#include "scheduler/cost_model.hpp"
#include "scheduler/device_registry.hpp"
#include "scheduler/task_graph.hpp"

namespace ih::sched {

class StaticPlanner {
public:
    Plan plan(const TaskGraph & graph, const DeviceRegistry & registry,
              const CostModel & model, const RuntimeSnapshot & snapshot) const;

    // Groups a router output by expert. Each task covers every route item for
    // one expert; the caller adds the tasks to a TaskGraph.
    static std::vector<Task> build_expert_tasks(const std::vector<RouteItem> & route,
                                                uint64_t bytes_per_expert,
                                                double flops_per_expert);

    // Every route item must appear exactly once across the tasks.
    static bool validate_exact_cover(const std::vector<Task> & tasks,
                                     const std::vector<RouteItem> & expected,
                                     std::string * error = nullptr);

    // Every task assigned once, known device, and (optionally) exact cover.
    static bool validate_plan(const TaskGraph & graph, const DeviceRegistry & registry,
                              const Plan & plan,
                              const std::vector<RouteItem> * expected_route = nullptr,
                              std::string * error = nullptr);
};

} // namespace ih::sched
