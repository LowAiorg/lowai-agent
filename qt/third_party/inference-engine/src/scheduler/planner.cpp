#include "scheduler/planner.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace ih::sched {

namespace {

std::map<std::pair<uint32_t, uint32_t>, int> count_route(const std::vector<RouteItem> & route) {
    std::map<std::pair<uint32_t, uint32_t>, int> counts;
    for (const RouteItem & item : route) {
        counts[{item.token, item.expert}] += 1;
    }
    return counts;
}

} // namespace

Plan StaticPlanner::plan(const TaskGraph & graph, const DeviceRegistry & registry,
                         const CostModel & model, const RuntimeSnapshot & snapshot) const {
    if (registry.devices().empty()) {
        throw std::invalid_argument("scheduler has no registered devices");
    }
    Plan plan;
    std::map<DeviceId, uint64_t> used_bytes;
    for (TaskId task_id : graph.topological_order()) {
        const Task & task = graph.task(task_id);
        const DeviceCaps * best = nullptr;
        CostEstimate best_cost;
        for (const DeviceCaps & device : registry.devices()) {
            if (device.budget_bytes > 0) {
                const uint64_t used = used_bytes[device.id];
                if (task.bytes > device.budget_bytes - std::min(used, device.budget_bytes)) {
                    continue;
                }
            }
            const CostEstimate cost = model.estimate(task, device, snapshot);
            if (best == nullptr || cost.seconds < best_cost.seconds) {
                best = &device;
                best_cost = cost;
            }
        }
        if (best == nullptr) {
            throw std::runtime_error("no device can fit task " + std::to_string(task_id));
        }
        used_bytes[best->id] += task.bytes;
        plan.assignments.push_back({task_id, best->id});
    }
    plan.validated = validate_plan(graph, registry, plan);
    return plan;
}

std::vector<Task> StaticPlanner::build_expert_tasks(const std::vector<RouteItem> & route,
                                                    uint64_t bytes_per_expert,
                                                    double flops_per_expert) {
    std::map<uint32_t, Task> by_expert;
    for (const RouteItem & item : route) {
        Task & task = by_expert[item.expert];
        task.op = OpKind::expert_gate_up;
        task.bytes = bytes_per_expert;
        task.flops = flops_per_expert;
        task.route.push_back(item);
    }
    std::vector<Task> tasks;
    tasks.reserve(by_expert.size());
    for (auto & entry : by_expert) {
        tasks.push_back(std::move(entry.second));
    }
    return tasks;
}

bool StaticPlanner::validate_exact_cover(const std::vector<Task> & tasks,
                                         const std::vector<RouteItem> & expected,
                                         std::string * error) {
    std::vector<RouteItem> actual;
    for (const Task & task : tasks) {
        actual.insert(actual.end(), task.route.begin(), task.route.end());
    }
    const auto actual_counts = count_route(actual);
    const auto expected_counts = count_route(expected);
    for (const auto & entry : actual_counts) {
        if (entry.second > 1) {
            if (error) {
                *error = "route item (" + std::to_string(entry.first.first) + "," +
                         std::to_string(entry.first.second) + ") covered more than once";
            }
            return false;
        }
    }
    if (actual_counts != expected_counts) {
        if (error) *error = "route items do not match the expected exact cover";
        return false;
    }
    if (error) error->clear();
    return true;
}

bool StaticPlanner::validate_plan(const TaskGraph & graph, const DeviceRegistry & registry,
                                  const Plan & plan,
                                  const std::vector<RouteItem> * expected_route,
                                  std::string * error) {
    std::set<TaskId> assigned;
    for (const Assignment & assignment : plan.assignments) {
        if (!assigned.insert(assignment.task).second) {
            if (error) *error = "task " + std::to_string(assignment.task) + " assigned twice";
            return false;
        }
        bool found = false;
        for (const Task & task : graph.tasks()) {
            if (task.id == assignment.task) {
                found = true;
                break;
            }
        }
        if (!found) {
            if (error) *error = "plan assigns unknown task " + std::to_string(assignment.task);
            return false;
        }
        if (registry.find(assignment.device) == nullptr) {
            if (error) *error = "plan assigns unknown device " + std::to_string(assignment.device);
            return false;
        }
    }
    if (assigned.size() != graph.tasks().size()) {
        if (error) *error = "plan does not assign every task";
        return false;
    }
    if (expected_route != nullptr &&
        !validate_exact_cover(graph.tasks(), *expected_route, error)) {
        return false;
    }
    // Without an expected route, reject duplicated route items across tasks.
    if (expected_route == nullptr) {
        std::set<std::pair<uint32_t, uint32_t>> seen;
        for (const Task & task : graph.tasks()) {
            for (const RouteItem & item : task.route) {
                if (!seen.insert({item.token, item.expert}).second) {
                    if (error) {
                        *error = "route item (" + std::to_string(item.token) + "," +
                                 std::to_string(item.expert) + ") appears in more than one task";
                    }
                    return false;
                }
            }
        }
    }
    if (error) error->clear();
    return true;
}

} // namespace ih::sched
