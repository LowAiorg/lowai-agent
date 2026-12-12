#pragma once

#include <string>
#include <vector>

#include "scheduler/types.hpp"

namespace ih::sched {

class TaskGraph {
public:
    TaskId add(Task task);
    const Task & task(TaskId id) const;
    const std::vector<Task> & tasks() const { return tasks_; }
    void depends(TaskId task, TaskId dependency);
    const std::vector<TaskId> & deps(TaskId id) const;

    bool validate_dag(std::string * error = nullptr) const;
    // Throws std::runtime_error if the graph contains a cycle.
    std::vector<TaskId> topological_order() const;

private:
    size_t index_of(TaskId id) const;

    std::vector<Task> tasks_;
    std::vector<std::vector<TaskId>> deps_;
    std::vector<TaskId> ids_;
    TaskId next_id_ = 1;
};

} // namespace ih::sched
