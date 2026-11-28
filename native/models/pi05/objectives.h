#pragma once
// Objectives by name: the public flow-matching objective is registered here; a private build registers its own with
// register_objective before the tests and benchmarks ask for it (FRT_TRAIN_OBJECTIVE, see tests/native/pi05/host_form.h).
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "models/pi05/objective.h"

namespace flashrt_train {
namespace pi05 {

using ObjectiveFactory = std::function<std::unique_ptr<Objective>()>;
void register_objective(const std::string& name, ObjectiveFactory factory);
// Throws for an unknown name; "flow_matching" and "policy" are always available.
std::unique_ptr<Objective> make_objective(const std::string& name);
std::vector<std::string> objective_names();

}  // namespace pi05
}  // namespace flashrt_train
