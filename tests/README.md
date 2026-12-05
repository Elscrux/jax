# NPU Plugin Test Suite (absltest version)

This directory contains tests for the NPU PJRT plugin using JAX's standard testing framework.

## Files

- `npu_plugin_test.py` - absltest-based test suite following JAX testing conventions

## Running Tests

### Run all tests:
```bash
cd /home/nickp/jax
python tests/npu_plugin_test.py
```

### Run specific test:
```bash
python tests/npu_plugin_test.py NPUPluginTest.test_multiply
```

### Run with verbosity:
```bash
python tests/npu_plugin_test.py -v
```

## Test Coverage

The test suite covers:

**Device & Basic Operations:**
- Device availability detection
- Array creation

**Arithmetic Operations (NPU Accelerated):**
- Element-wise multiply
- Element-wise add
- Element-wise subtract
- Matrix multiplication (dot product)
- Large matrix multiplication (64x64)

**Activation Functions (NPU Accelerated):**
- Sigmoid/Logistic

**Neural Network Operations (NPU Accelerated):**
- 2D convolution
- Batch normalization inference
- Max pooling

**JAX Transformations:**
- JIT compilation
- Gradient computation
- Vectorization (vmap)

## Requirements

- JAX installed in development mode
- NPU plugin deployed (`pip install -e jax_plugins/npu`)
- `absl-py` package: `pip install absl-py`

## Numerical Tolerance

Tests use `NUMERICAL_TOLERANCE = 0.5` to account for BF16 precision used by the NPU. This is significantly higher than typical FP32 tests but expected for NPU operations.

## Platform Detection

The NPU plugin wraps the XLA Interpreter client, so tests check for both `'npu'` and `'interpreter'` platforms. The actual acceleration happens at the HLO evaluation level through NPU handlers.

## Debugging

If tests fail:
1. Check for stale NPU lock files: `rm /tmp/qant/iris_0.lock`
2. Verify plugin is loaded: Look for "Creating PJRT Client from myplugin_pjrt.cc" in output
3. Check opcode logging: `[OPCODE]`, `[NPU]`, and `[CPU]` messages show which device handles each operation
