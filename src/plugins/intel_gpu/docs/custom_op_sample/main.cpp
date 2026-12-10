// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Minimal example of a custom GPU kernel in OpenVINO.
// Usage: gpu_custom_op <path to custom_swiglu.xml>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <openvino/openvino.hpp>
#include <openvino/op/op.hpp>
#include <openvino/op/parameter.hpp>

// 1. The operation. OpenVINO uses this class to compute output shapes and types;
//    the GPU kernel that does the math is in custom_swiglu.cl.
class CustomSwiGLU : public ov::op::Op {
public:
    OPENVINO_OP("CustomSwiGLU");

    CustomSwiGLU() = default;
    CustomSwiGLU(const ov::Output<ov::Node>& gate, const ov::Output<ov::Node>& up, float beta)
        : Op({gate, up}),
          m_beta(beta) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<CustomSwiGLU>(inputs[0], inputs[1], m_beta);
    }

    // Attributes visited here become #defines in the kernel (see the XML file)
    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("beta", m_beta);
        return true;
    }

private:
    float m_beta = 1.0f;
};

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <path to custom_swiglu.xml>\n";
        return 1;
    }
    const size_t hidden = 16;
    const float beta = 1.0f;

    // 2. A model with the custom op. The sequence length is dynamic, as in an LLM.
    const ov::PartialShape shape{1, -1, static_cast<int64_t>(hidden)};
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto up = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto swiglu = std::make_shared<CustomSwiGLU>(gate, up, beta);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{swiglu}, ov::ParameterVector{gate, up});

    // 3. Compile for the GPU and point the plugin to the kernel description.
    ov::Core core;
    core.add_extension(std::make_shared<ov::OpExtension<CustomSwiGLU>>());  // optional here; needed to load model files with this op
    auto compiled = core.compile_model(model, "GPU", {{"CONFIG_FILE", argv[1]}});
    auto request = compiled.create_infer_request();

    // 4. Run two sequence lengths and compare with a CPU reference.
    for (size_t seq : {3, 7}) {
        ov::Tensor gate_in(ov::element::f32, {1, seq, hidden});
        ov::Tensor up_in(ov::element::f32, {1, seq, hidden});
        float* g = gate_in.data<float>();
        float* u = up_in.data<float>();
        for (size_t i = 0; i < gate_in.get_size(); i++) {
            g[i] = 0.25f * static_cast<float>(i % 17) - 2.0f;
            u[i] = 0.1f * static_cast<float>(i % 7);
        }

        request.set_input_tensor(0, gate_in);
        request.set_input_tensor(1, up_in);
        request.infer();

        const ov::Tensor out = request.get_output_tensor();
        const float* o = out.data<float>();
        float max_err = 0.0f;
        for (size_t i = 0; i < out.get_size(); i++) {
            const float expected = g[i] / (1.0f + std::exp(-beta * g[i])) * u[i];
            max_err = std::max(max_err, std::abs(o[i] - expected));
        }
        std::cout << "seq=" << seq << " output shape " << out.get_shape() << " max error " << max_err << "\n";
    }
    return 0;
}
