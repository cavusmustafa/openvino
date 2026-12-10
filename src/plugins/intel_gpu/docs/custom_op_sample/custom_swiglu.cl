// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// out = silu(gate) * up, where silu(x) = x * sigmoid(BETA * x)
//
// INPUT0_TYPE, INPUT1_TYPE and OUTPUT0_TYPE are defined by the GPU plugin.
// BETA is defined from the operation's "beta" attribute (see custom_swiglu.xml).
__kernel void custom_swiglu(const __global INPUT0_TYPE* gate,
                            const __global INPUT1_TYPE* up,
                            __global OUTPUT0_TYPE* out) {
    const uint i = get_global_id(0);  // one work-item per output element

    const float g = convert_float(gate[i]);
    const float u = convert_float(up[i]);
    out[i] = (OUTPUT0_TYPE)(g / (1.0f + exp(-(float)BETA * g)) * u);
}
