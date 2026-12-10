# Custom GPU Kernels in OpenVINO: a Minimal Guide

The OpenVINO GPU plugin (the part of OpenVINO that runs models on Intel GPUs) lets you run an operation with your own OpenCL kernel.
This folder has a small working example and a list of what works and what does not.

The example adds **CustomSwiGLU**, the activation used in the feed-forward layers of most LLMs:

```
out = silu(gate) * up,   silu(x) = x * sigmoid(beta * x)
```

Tested with the OpenVINO 2026.5 release and with master (commit `de814b235b`, 8 December 2026) on an Intel Core Ultra 7 356H (Arc iGPU).

## Terms

| Term | Meaning |
|---|---|
| Operation (op) | A node in an OpenVINO model, such as MatMul or Softmax. |
| Kernel | A function that runs on the GPU. Here it is written in OpenCL C, a C dialect for GPUs. |
| Work-item | One GPU thread running the kernel. The *global size* is the number of work-items. |
| Static / dynamic shape | A static shape is fixed when the model is compiled. A dynamic shape (such as the sequence length of an LLM) is only known when the model runs. |

## How it works

![How a custom kernel is loaded and run](custom_op_flow.svg)

You provide three things:

1. **An operation class in C++.** OpenVINO uses it to compute the output shape and type. It does not do the math.
2. **A kernel in OpenCL C.** It does the math.
3. **An XML file** that connects the two: which op the kernel is for, which op input or output goes to which kernel argument, and how many work-items to start.

When you compile a model for the GPU and pass the XML file, the GPU plugin replaces every op whose type name matches the XML with your kernel.
Before compiling the kernel, the plugin puts generated `#define`s in front of your source: data types, shapes, and the op's attributes.
With static shapes the kernel is compiled inside `compile_model()`; with dynamic shapes it is compiled on the first `infer()` of each new shape.

## Steps to add your own kernel

**1. Write the operation class** ([main.cpp](main.cpp)). Derive from `ov::op::Op` and implement three methods:

- `validate_and_infer_types()`: sets the output shape and type from the inputs.
- `clone_with_new_inputs()`: makes a copy. The GPU plugin uses it to compute output shapes at run time.
- `visit_attributes()`: lists the attributes. Each one can become a `#define` in the kernel.

**2. Write the kernel** ([custom_swiglu.cl](custom_swiglu.cl)). Use the generated macros instead of fixed types and sizes:

| Macro | Value for a `[1, 7, 16]` f16 input | Meaning |
|---|---|---|
| `INPUT0_TYPE` | `half` | Element type |
| `INPUT0_DIMS[i]` | `1, 7, 16, 1` | Shape as 4 numbers: B, F, Y, X (see below) |
| `INPUT0_PITCHES[i]` | `112, 16, 1, 1` | Step between neighbours in each dimension, in elements |
| `INPUT0_OFFSET` | `0` | Index of the first element (non-zero if the tensor has padding, i.e. unused space around the data) |

The same macros exist for every input (`INPUT1_...`) and output.
B, F, Y, X are just the plugin's labels for dimensions 0 to 3 (they come from image models). A 3D shape `[1, 7, 16]` becomes B=1, F=7, Y=16, X=1.

**3. Write the XML file** ([custom_swiglu.xml](custom_swiglu.xml)):

![How the XML connects the op to the kernel](custom_op_wiring.svg)

- `<Kernel entry=...>`: the kernel function name and its source files (paths relative to the XML).
- `<Define>`: turns an op attribute into a `#define`, with a default if the attribute is missing.
- `<Tensor>`: maps an op input or output (`port-index`) to a kernel argument (`arg-index`).
- `<WorkSizes global=...>`: the number of work-items, as an expression of the output's B, F, Y, X. An optional `local=` sets the work-group size (work-items that run together and can share fast local memory).
- `type="SimpleGPU" version="1"` and `format="BFYX"`: copy as is.

**4. Compile the model with the XML file:**

```cpp
core.compile_model(model, "GPU", {{"CONFIG_FILE", "custom_swiglu.xml"}});  // path relative to the current directory
```

If you load the model from OpenVINO model files (`.xml` + `.bin`), also register the op class with `core.add_extension(...)` so the model reader knows it.

## The sample

[main.cpp](main.cpp) defines the `CustomSwiGLU` op, builds a model with a dynamic sequence length, runs it on the GPU for two lengths and checks the result against a CPU reference.
[CMakeLists.txt](CMakeLists.txt) builds it against an installed OpenVINO. The whole kernel:

```c
__kernel void custom_swiglu(const __global INPUT0_TYPE* gate,
                            const __global INPUT1_TYPE* up,
                            __global OUTPUT0_TYPE* out) {
    const uint i = get_global_id(0);  // one work-item per output element

    const float g = convert_float(gate[i]);
    const float u = convert_float(up[i]);
    out[i] = (OUTPUT0_TYPE)(g / (1.0f + exp(-(float)BETA * g)) * u);
}
```

Notes:

- The GPU runs in f16 (half precision) by default: the plugin converts the f32 inputs to f16 before the kernel and the result back after it, so `INPUT0_TYPE` is `half`. Computing in `float` inside the kernel keeps the error small.
- Using `i` directly as the element index works because the inputs have no padding. For padded inputs, use `INPUT0_OFFSET` and `INPUT0_PITCHES`.
- `BETA` arrives as `#define BETA 1.000000`. The `(float)` cast avoids double-precision math, which many GPUs do not support.

## Reproduce

Requires an OpenVINO release package (2026.5 used here), CMake 3.13 or newer, a C++17 compiler and an Intel GPU with its driver.

```sh
source <openvino_install>/setupvars.sh
cd <folder of this README>
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/gpu_custom_op custom_swiglu.xml
```

Expected output:

```
seq=3 output shape [1,3,16] max error 0.000187129
seq=7 output shape [1,7,16] max error 0.000187129
```

To check that your kernel is used, list the layers of the compiled model. The op shows up as `CustomGPUPrimitive`:

```cpp
for (auto& op : compiled.get_runtime_model()->get_ordered_ops())
    std::cout << op->get_friendly_name() << " " << op->get_rt_info().at("layerType").as<std::string>() << "\n";
```

**Debugging.** `printf` works inside kernels. If the kernel does not compile, the error does not include the compiler message: `infer()` throws `CL_BUILD_PROGRAM_FAILURE` (with static shapes, `compile_model()` throws `ProgramBuilder build failed`).
To see the message, compile the file with Intel's offline compiler `ocloc` (Ubuntu package `intel-ocloc`), defining the macros your kernel uses.
`-device` takes the GPU's codename (`ptl` = Panther Lake) or its PCI device ID, which `clinfo` shows:

```sh
ocloc compile -file custom_swiglu.cl -device ptl \
      -options "-DINPUT0_TYPE=half -DINPUT1_TYPE=half -DOUTPUT0_TYPE=half -DBETA=1.0"
```

## Limitations

Rows marked *(tested)* were confirmed by running code; the others come from reading the plugin source.

| Limitation | Details |
|---|---|
| One kernel per op | Exactly one OpenCL C kernel, started once. No sequence of kernels (for example partial sums followed by a final sum) and no other kernel languages. |
| New shape means new compile *(tested)* | Shapes are `#define`s, so the kernel is compiled again for each new input shape. Measured: 130-160 ms on the first run of each shape, under 1 ms afterwards. Fine for static shapes, costly when the sequence length changes on every call. |
| Few data types | f32, f16, i32, i64, i8 and u8 only. No bf16, no 4-bit or 2-bit packed types. |
| Up to 4 dimensions *(tested)* | Shapes are described as B, F, Y, X. A 5D input fails at `infer()` with `Unexpected elements count for output tensor`. |
| No run-time scalars | Attributes are compile-time constants. Values that change between inferences must be passed as tensors. |
| Scratch buffers | Extra working buffers (`<Tensor type="internal" size=...>`) always have input 0's element type, and their size must fit in a 32-bit integer. |
| No model state or in-place writes | The kernel cannot read or write model state (such as an LLM's KV cache variables) and cannot write its output into an input buffer. |
| No fusion | The plugin never merges a custom kernel with neighbouring ops. |
| Multiple outputs | Work only with dynamic shapes. |
| Matching by type name only *(tested)* | You can replace a built-in op (a custom `Swish` kernel replaced the built-in one), but only ops that survive the plugin's graph rewrites. For example, MatMul is converted to FullyConnected before kernels are chosen. |

Bugs found while testing (all *tested*):

| Problem | What happens |
|---|---|
| Model cache with dynamic shapes | OpenVINO 2026.5: with `CACHE_DIR` set, the second run loads the model from the cache and crashes (segmentation fault) on the first inference, because the cache does not save the op class and the work-size rules. Static shapes work. **Fixed on master** by PR #39217. |
| `<WorkSizes dim="input,N">` (size from input N instead of the output) with dynamic shapes | 2026.5 and master: `compile_model` fails with `to_shape was called on a dynamic shape`. Use the default (output shape) instead. |
| `<Data>` (constant buffer) inside `<Buffers>` | 2026.5 and master: shown in the plugin's own example XML, but `compile_model` fails with `Invalid custom layer param type`. |

## When to use it

Good fit: simple ops where each output element is computed on its own (activations, element-wise math, table lookups), static shapes or a small number of shapes, quick experiments with a new kernel.

Poor fit: kernels that need several steps, model state (KV cache), packed low-bit weights, or shapes that change on every call. These need a built-in GPU plugin implementation instead.

## Where the code is

| Part | File (under `src/plugins/intel_gpu/`) |
|---|---|
| XML parsing | `src/plugin/custom_layer.cpp` |
| Op to kernel step | `src/plugin/ops/custom.cpp` |
| `#define` generation and kernel launch | `src/graph/impls/ocl/custom_primitive.cpp` |
| Run-time output shapes | `src/graph/include/custom_gpu_primitive_inst.h` |
| Tests | `tests/functional/custom_op/` |
