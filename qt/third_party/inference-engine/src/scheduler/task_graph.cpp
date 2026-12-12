#include "scheduler/task_graph.hpp"

#include <algorithm>
#include <functional>
#include <queue>
#include <stdexcept>

namespace ih::sched {

size_t TaskGraph::index_of(TaskId id) const {
    const auto it = std::find(ids_.begin(), ids_.end(), id);
    if (it == ids_.end()) {
        throw std::invalid_argument("unknown task id " + std::to_string(id));
    }
    return static_cast<size_t>(it - ids_.begin());
}

TaskId TaskGraph::add(Task task) {
    if (task.id == 0) {
        task.id = next_id_++;
    } else if (task.id >= next_id_) {
        next_id_ = task.id + 1;
    }
    if (std::find(ids_.begin(), ids_.end(), task.id) != ids_.end()) {
        throw std::invalid_argument("duplicate task id " + std::to_string(task.id));
    }
    ids_.push_back(task.id);
    tasks_.push_back(std::move(task));
    deps_.emplace_back();
    return ids_.back();
}

const Task & TaskGraph::task(TaskId id) const {
    return tasks_[index_of(id)];
}

void TaskGraph::depends(TaskId task, TaskId dependency) {
    const size_t task_index = index_of(task);
    index_of(dependency);
    auto & list = deps_[task_index];
    if (std::find(list.begin(), list.end(), dependency) == list.end()) {
        list.push_back(dependency);
    }
}

const std::vector<TaskId> & TaskGraph::deps(TaskId id) const {
    return deps_[index_of(id)];
}

bool TaskGraph::validate_dag(std::string * error) const {
    std::vector<int> state(tasks_.size(), 0);  // 0 unvisited, 1 visiting, 2 done
    std::function<bool(size_t)> visit = [&](size_t index) -> bool {
        if (state[index] == 1) {
            if (error) *error = "cycle at task " + std::to_string(ids_[index]);
            return false;
        }
        if (state[index] == 2) return true;
        state[index] = 1;
        for (TaskId dependency : deps_[index]) {
            size_t dependency_index = 0;
            try {
                dependency_index = index_of(dependency);
            } catch (const std::exception &) {
                if (error) {
                    *error = "task " + std::to_string(ids_[index]) +
                             " depends on unknown task " + std::to_string(dependency);
                }
                return false;
            }
            if (!visit(dependency_index)) return false;
        }
        state[index] = 2;
        return true;
    };
    for (size_t index = 0; index < tasks_.size(); ++index) {
        if (!visit(index)) return false;
    }
    if (error) error->clear();
    return true;
}

std::vector<TaskId> TaskGraph::topological_order() const {
    std::string error;
    if (!validate_dag(&error)) throw std::runtime_error(error);

    std::vector<int64_t> indegree(tasks_.size(), 0);
    std::vector<std::vector<size_t>> children(tasks_.size());
    for (size_t index = 0; index < deps_.size(); ++index) {
        indegree[index] = static_cast<int64_t>(deps_[index].size());
        for (TaskId dependency : deps_[index]) {
            children[index_of(dependency)].push_back(index);
        }
    }
    std::queue<size_t> ready;
    for (size_t index = 0; index < tasks_.size(); ++index) {
        if (indegree[index] == 0) ready.push(index);
    }
    std::vector<TaskId> order;
    while (!ready.empty()) {
        const size_t index = ready.front();
        ready.pop();
        order.push_back(ids_[index]);
        for (size_t child : children[index]) {
            if (--indegree[child] == 0) ready.push(child);
        }
    }
    if (order.size() != tasks_.size()) {
        throw std::runtime_error("task graph contains a cycle");
    }
    return order;
}

} // namespace ih::sched
