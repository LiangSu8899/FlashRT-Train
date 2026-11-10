#include "models/pi05/objectives.h"

#include <map>
#include <stdexcept>

#include "models/pi05/flow_matching.h"
#include "models/pi05/policy_objective.h"

namespace flashrt_train {
namespace pi05 {
namespace {

std::map<std::string, ObjectiveFactory>& registry() {
  static std::map<std::string, ObjectiveFactory> factories = {
      {"flow_matching", [] { return std::unique_ptr<Objective>(new FlowMatchingObjective()); }},
      {"policy", [] { return std::unique_ptr<Objective>(new PolicyObjective()); }},
  };
  return factories;
}

}  // namespace

void register_objective(const std::string& name, ObjectiveFactory factory) { registry()[name] = std::move(factory); }

std::unique_ptr<Objective> make_objective(const std::string& name) {
  const auto it = registry().find(name);
  if (it == registry().end()) throw std::runtime_error("unknown objective: " + name);
  return it->second();
}

std::vector<std::string> objective_names() {
  std::vector<std::string> names;
  for (const auto& [name, _] : registry()) names.push_back(name);
  return names;
}

}  // namespace pi05
}  // namespace flashrt_train
