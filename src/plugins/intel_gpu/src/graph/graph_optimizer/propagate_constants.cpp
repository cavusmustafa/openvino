// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "data_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "mutable_data_inst.h"
#include "pass_manager.h"
#include "program_node.h"
#include "registry/implementation_manager.hpp"
#ifdef ENABLE_ONEDNN_FOR_GPU
#    include "graph/impls/onednn/utils.hpp"
#    include "reorder_inst.h"
#endif  // ENABLE_ONEDNN_FOR_GPU
#include <functional>
#include <list>
#include <unordered_map>
#include <memory>
#include <queue>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace cldnn;

namespace {
// Attempts to reselect an appropriate implementation for a node after
// propagate_constants transforms dynamic inputs into static data.
// Refreshes stale output layouts before building kernel params to avoid
// incorrect shape_type classification.
void try_reselect_impl_for_node(program_node* node) {
    bool can_select_impl = !node->is_type<data>() && (!node->is_type<mutable_data>() || !node->get_dependencies().empty());
    if (!can_select_impl) {
        return;
    }

    auto* selected_impl = node->get_selected_impl();
    bool has_selected_impl = selected_impl != nullptr;
    bool need_new_impl_selection = !has_selected_impl;

    if (has_selected_impl) {
        bool is_node_dynamic = node->get_output_layout(false).is_dynamic();
        bool is_impl_dynamic = selected_impl->is_dynamic();
        need_new_impl_selection = (is_node_dynamic != is_impl_dynamic);
    }

    if (!need_new_impl_selection) {
        return;
    }

    // Refresh stale output layouts before building kernel params.
    // After invalidate_users(), cached output_layouts may still reflect
    // the old dynamic shape. Recomputing ensures get_kernel_impl_params()
    // uses up-to-date layouts for accurate shape_type determination.
    if (!node->is_all_valid_output_layouts()) {
        node->get_output_layouts(false);
    }

    auto params = node->get_kernel_impl_params();
    auto shape_type = ImplementationManager::get_shape_type(*params);
    if (shape_type == shape_types::dynamic_shape) {
        return;
    }

    auto selected_impl_manager = node->type()->choose_impl(*node, shape_type);
    std::string fail_reason;
    try {
        if (selected_impl_manager) {
            node->set_selected_impl(selected_impl_manager->create(*node, *params));
        } else {
            fail_reason = "choose_impl returned nullptr (no matching implementation found)";
        }
    } catch (const std::exception& e) {
        fail_reason = e.what();
    }

    OPENVINO_ASSERT(node->get_selected_impl() != nullptr,
                    "[GPU] Failed to select implementation after propagate_constants"
                    "\nname:",
                    node->id(),
                    "\ntype: ",
                    node->get_primitive()->type_string(),
                    "\noriginal_type: ",
                    node->get_primitive()->origin_op_type_name,
                    " ",
                    fail_reason);
}

}  // namespace

// ToDo remove friendship relation from  program_node and program
void propagate_constants::run(program& p) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, "pass::PropagateConstants");
    for (const auto& node : p.get_processing_order()) {
        if (node->is_constant()) {
            handle_constant(p, *node);
        }
    }
    // Get OneDNN impls from the main program and propagate them to the internal program
    auto onednn_impls = p.get_layout_optimizer().get_all_onednn_impls_optimization_attribute();
    auto&& to_replace = calculate(p.get_engine(), p.get_config(), p.get_task_executor(), onednn_impls);

    // remove all nodes which are no longer relevant, i.e. nodes which:
    // 1. are constants, and
    // 2. do not have non-const user (so their data are not used during inference), and
    // 3. are not marked as outputs.
    // in case if node has either non-const user or is marked as output, it should be replace with cldnn::data rather
    // than removed (see next loop)
    auto proc_itr = p.get_processing_order().begin();
    while (proc_itr != p.get_processing_order().end()) {
        const auto& node = (*proc_itr++);
        if (!node->is_constant()) {
            continue;
        }
        if (has_non_const_user(*node) || (node->is_output() && !node->is_type<data>())) {
            continue;
        }

        auto& users = node->users;
        auto& deps = node->dependencies;

        for (size_t idx = 0; idx < deps.size(); idx++) {
            deps.at(idx).first->users.remove(node);
        }
        deps.clear();

        for (auto& usr : users) {
            auto& usr_deps = usr->dependencies;
            usr_deps.erase(std::remove_if(usr_deps.begin(),
                                          usr_deps.end(),
                                          [&](const std::pair<program_node*, int>& dep) {
                                              return node == dep.first;
                                          }),
                           usr_deps.end());
        }
        users.clear();

        if (!node->is_output()) {
            auto rem = p.remove_if_dangling(*node);
            assert(rem && "Non-output constant node which has only constant users should have been removed during constants "
                          "propagation pass");
            (void)rem;
        }
    }

    // replace all constant nodes which are relevant for inference (either used by non-const user or marked as output)
    // with recomputed cldnn::data
    std::unordered_set<program_node*> reselection_targets;
    for (auto& entry : to_replace) {
        auto& id_to_replace = std::get<0>(entry);
        auto mem_impl = std::get<1>(entry);
        auto cache_info = std::get<2>(entry);
        auto cache_manager = std::get<0>(cache_info);
        auto in_layout = std::get<1>(cache_info);
        auto reorder = std::get<2>(cache_info);

        auto const_data = std::make_shared<data>("_cldnn_const_prop_" + id_to_replace,
                                                 mem_impl, /* <<< REMOVE ME WHEN POSSIBLE */
                                                 cache_manager);
        auto& new_node = p.get_or_create(const_data);
        auto& curr_node = p.get_node(id_to_replace);

        // Remove dependencies
        auto curr_node_deps = curr_node.get_dependencies();
        for (auto& dep : curr_node_deps) {
            auto dep_users = dep.first->get_users();
            for (auto& dep_user : dep_users) {
                if (dep_user == &curr_node) {
                    p.remove_connection(*dep.first, curr_node);
                }
            }
        }

        if (in_layout && reorder) {
            new_node.as<data>().get_primitive()->cache_info->apply_reorder(in_layout, reorder);
        }

        curr_node.dependencies.clear();
        // remove all constant users (as they will be either removed or replaced by cldnn::data which does not have any
        // dependencies)
        curr_node.users.erase(std::remove_if(curr_node.users.begin(),
                                             curr_node.users.end(),
                                             [](program_node* node) {
                                                 return node->is_constant();
                                             }),
                              curr_node.users.end());
        bool was_dynamic = curr_node.get_output_layout().is_dynamic();
        p.replace(curr_node, new_node);
        new_node.recalc_output_layout(was_dynamic);

        // Collect transitively affected user nodes when dynamic → static transition occurs.
        // Only users of constants that transitioned from dynamic to static need impl reselection.
        if (was_dynamic && !new_node.get_output_layout(false).is_dynamic()) {
            std::queue<program_node*> queue;
            for (const auto& user : new_node.get_users()) {
                queue.push(user);
            }
            while (!queue.empty()) {
                auto* n = queue.front();
                queue.pop();
                if (reselection_targets.count(n) > 0) {
                    continue;
                }
                reselection_targets.insert(n);
                if (!n->is_all_valid_output_layouts()) {
                    for (const auto& user : n->get_users()) {
                        queue.push(user);
                    }
                }
            }
        }
    }

    // propagate_constants is executed after compile_graph pass.
    // If some users become static due to propagated constants, they can end up without selected_impl.
    // Re-select implementation for affected nodes to avoid runtime _impl-nullptr validation failure.
    for (auto* node : reselection_targets) {
        try_reselect_impl_for_node(node);
    }
}

bool propagate_constants::has_non_const_user(program_node& node) const {
    if (!node.is_constant()) {
        return true;
    }
    for (const auto& user : node.get_users()) {
        if (!user->is_constant()) {
            return true;
        }
    }
    return false;
}

using cache_tuple = std::tuple<std::shared_ptr<weightless_cache_manager>, std::shared_ptr<layout>, std::shared_ptr<reorder>>;

std::list<std::tuple<primitive_id, memory::ptr, cache_tuple>> propagate_constants::calculate(engine& engine,
                                                                                             const ExecutionConfig& config,
                                                                                             std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
                                                                                             const std::map<primitive_type_id, bool>& onednn_impls) {
    if (!has_non_trivial_constants) {
        return {};
    }

    // The constant subgraphs are computed in batches of connected components, and the inputs that only constant
    // nodes use are released after each batch: one network for all of them keeps every input and every output alive
    // at the same time (for example all grouped scales and zero points of compressed weights and their reorders).
    std::unordered_map<program_node*, program_node*> parent;
    for (auto& n : nodes) {
        parent[n.get()] = n.get();
    }
    std::function<program_node*(program_node*)> find = [&](program_node* x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (auto& n : nodes) {
        for (auto& dep : n->get_dependencies()) {
            if (parent.count(dep.first)) {
                parent[find(n.get())] = find(dep.first);
            }
        }
    }
    std::unordered_map<program_node*, size_t> comp_index;
    std::vector<std::vector<std::shared_ptr<program_node>>> comps;
    for (auto& n : nodes) {
        auto root = find(n.get());
        auto it = comp_index.find(root);
        if (it == comp_index.end()) {
            it = comp_index.emplace(root, comps.size()).first;
            comps.emplace_back();
        }
        comps[it->second].push_back(n);
    }
    const std::unordered_set<primitive_id> all_outputs(const_outputs.begin(), const_outputs.end());
    std::unordered_set<program_node*> inputs(const_inputs.size());
    for (auto* cin : const_inputs) {
        inputs.insert(cin);
    }

    constexpr size_t batch_bytes = 64 * 1024 * 1024;
    std::list<std::tuple<primitive_id, memory::ptr, cache_tuple>> ret;
    size_t first = 0;
    while (first < comps.size()) {
        std::set<std::shared_ptr<program_node>> batch_nodes;
        std::vector<primitive_id> batch_outputs;
        std::vector<typed_program_node<data>*> batch_inputs;
        size_t bytes = 0;
        size_t last = first;
        for (; last < comps.size() && (last == first || bytes < batch_bytes); ++last) {
            for (auto& n : comps[last]) {
                batch_nodes.insert(n);
                if (all_outputs.count(n->id())) {
                    batch_outputs.push_back(n->id());
                    if (!n->get_output_layout(false).is_dynamic()) {
                        bytes += n->get_output_layout(false).bytes_count();
                    }
                }
                if (inputs.count(n.get())) {
                    batch_inputs.push_back(&n->as<data>());
                }
            }
        }
        first = last;
        if (batch_outputs.empty()) {
            continue;
        }

        ExecutionConfig cf_config = config.clone();
        cf_config.set_property(ov::intel_gpu::optimize_data(false));
        cf_config.set_property(ov::intel_gpu::custom_outputs(batch_outputs));
        cf_config.finalize(engine);
        auto prog = program::build_program(engine, batch_nodes, cf_config, task_executor, true, onednn_impls);
        network::ptr net = network::allocate_network(engine, prog, true, true);
        std::map<primitive_id, cache_tuple> weightless_cache_map;
        for (auto* cin : batch_inputs) {
            net->set_input_data(cin->id(), cin->get_attached_memory_ptr());

            auto users = cin->get_users();
            if (users.size() == 1 && users.front()->is_type<reorder>()) {
                auto rprim = users.front()->as<reorder>().get_primitive();
                auto copy = std::shared_ptr<reorder>(new reorder(*rprim));
                auto id = rprim->id;
                auto cache_ptr = cin->as<data>().get_primitive()->cache_info;
                auto layout_ptr = std::make_shared<layout>(cin->get_output_layout());
                weightless_cache_map.emplace(id, std::make_tuple(cache_ptr, layout_ptr, copy));
            }
        }

        net->execute({});
        net->reset_execution(true);  // wait for computations to complete
        for (auto& out : net->get_outputs()) {
            cache_tuple cache_info{};
            auto it = weightless_cache_map.find(out->id());
            if (it != weightless_cache_map.end()) {
                cache_info = it->second;
            }
            ret.push_back({out->id(), out->output_memory_ptr(), cache_info});
        }
        net.reset();
        prog.reset();

        // run() removes an input whose users are all constant nodes: release its data now.
        for (auto* cin : batch_inputs) {
            if (!has_non_const_user(*cin) && !cin->is_output()) {
                cin->release_folded_memory();
            }
        }
    }

    return ret;
}

void propagate_constants::handle_constant(program& prog, program_node& node) {
    if (!node.is_type<data>()) {
        add_constant(prog, node);
        if (has_non_const_user(node)) {
            const_outputs.push_back(node.id());
        }
    }
}

void propagate_constants::add_constant(program& prog, program_node& node) {
    if (node.is_type<data>()) {
        return;
    }
    nodes.insert(prog.get_node_ptr(node.get_primitive()->id));
    has_non_trivial_constants = true;

    // if a node is either an endpoint or an output, always add it as an output
    if (node.is_endpoint() || node.is_output()) {
        const_outputs.push_back(node.id());
    }

    // if a non-tirivial constant has a trivial input, add this input as an input for our network
    add_deps_to_tpl(prog, node.get_dependencies());

#ifdef ENABLE_ONEDNN_FOR_GPU
    // Add reorder to transpose when the impl type of reorder is onednn and the weights for deconvolution should be transposed.
    bool is_reorder_weights = node.is_type<reorder>() && node.as<reorder>().get_primitive()->weights_reorder_params;
    if (is_reorder_weights) {
        const auto& weights_params = node.as<reorder>().get_primitive()->weights_reorder_params;
        auto onednn_weights_params = std::dynamic_pointer_cast<onednn::WeightsReorderParamsOneDNN>(weights_params);
        if (onednn_weights_params != nullptr && onednn_weights_params->should_be_transposed()) {
            auto& prev = node.get_dependency(0);
            cldnn::primitive_id rotate_reorder_id = prev.id() + "_rotate_reorder";
            auto grouped = weights_params->get_grouped();
            auto layout = weights_params->get_input_layout().convert_to_weights_layout(grouped);
            auto rotate_weights_params = std::make_shared<WeightsReorderParams>(layout, layout, true, grouped);
            auto rotate_prim = std::make_shared<cldnn::reorder>(rotate_reorder_id, prev.id(), rotate_weights_params);
            auto& rotate_node = prog.get_or_create(rotate_prim);
            prog.add_intermediate(rotate_node, node, 0);
            prog.get_or_create(rotate_prim).recalc_output_layouts(false);
            nodes.insert(prog.get_node_ptr(rotate_node.id()));
            GPU_DEBUG_LOG << "Added " << rotate_reorder_id << " for transposing weights before " << node.id() << std::endl;
        }
    }
#endif  // ENABLE_ONEDNN_FOR_GPU
}

void propagate_constants::add_deps_to_tpl(program& prog, const std::vector<std::pair<program_node*, int32_t>>& deps) {
    /*
    Nodes can share dependencies, if we already have dep in tpl, don't add it again.
    example:
    C   <--- shared dep
    / \
    /   \
    A     B
    */
    for (const auto& dep : deps) {
        if (dep.first->is_type<data>()) {
            auto dep_ptr = prog.get_node_ptr(dep.first->get_primitive()->id);
            if (nodes.find(dep_ptr) == nodes.end()) {
                nodes.insert(dep_ptr);
                const_inputs.push_back(&dep.first->as<data>());
            }
        }
    }
}
