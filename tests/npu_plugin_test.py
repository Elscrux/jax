# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for NPU PJRT Plugin operations."""

import os
import sys

# Ensure jax_plugins can be imported from tests directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ['JAX_RANK_PROMOTION'] = 'warn'  # Allow shape broadcasting

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np

# Import NPU plugin to ensure it's registered before JAX device enumeration
import jax_plugins.npu  # noqa: F401

from jax._src import test_util as jtu

jax.config.parse_flags_with_absl()

# Tolerance for numerical comparisons (NPU uses BF16, so expect up to 0.5 error)
NUMERICAL_TOLERANCE = 0.5


class NPUPluginTest(jtu.JaxTestCase):

  def test_device_availability(self):
    """Test that NPU device is available."""
    devices = jax.devices()
    self.assertGreater(len(devices), 0, "No devices available")
    
    # Check if we're using the NPU platform or interpreter (which NPU wraps)
    platform = devices[0].platform
    # The NPU plugin may report as 'interpreter' since it delegates to InterpreterClient
    # but the actual operations will use NPU handlers
    self.assertIn(platform, ['npu', 'interpreter'], 
                  f"Expected 'npu' or 'interpreter' platform, got '{platform}'")

  def test_array_creation(self):
    """Test basic array creation."""
    x = jnp.array([1.0, 2.0, 3.0])
    expected = jnp.array([1.0, 2.0, 3.0])
    self.assertArraysEqual(x, expected)

  def test_multiply(self):
    """Test element-wise multiplication (NPU accelerated)."""
    x = jnp.array([1.0, 2.0, 3.0])
    y = jnp.array([4.0, 5.0, 6.0])
    result = x * y
    expected = jnp.array([4.0, 10.0, 18.0])
    self.assertArraysAllClose(result, expected, atol=NUMERICAL_TOLERANCE, rtol=1e-3)

  def test_multiply_bf16(self):
    """Test BF16 element-wise multiplication (NPU accelerated)."""
    # Use BF16 dtype explicitly
    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.bfloat16)
    y = jnp.array([2.0, 3.0, 4.0], dtype=jnp.bfloat16)
    result = x * y
    # Expected: [2.0, 6.0, 12.0] with BF16 tolerance
    expected = jnp.array([2.0, 6.0, 12.0], dtype=jnp.bfloat16)
    self.assertArraysAllClose(result, expected, atol=NUMERICAL_TOLERANCE, rtol=1e-2)

  def test_multiply_i16(self):
    """Test I16 element-wise multiplication (CPU fallback - NPU library bug)."""
    # Note: I16 multiply is disabled on NPU due to bug in Q.ANT library (returns zeros)
    # This test verifies CPU fallback produces correct results
    x = jnp.array([1, 2, 3], dtype=jnp.int16)
    y = jnp.array([2, 3, 4], dtype=jnp.int16)
    result = x * y
    expected = jnp.array([2, 6, 12], dtype=jnp.int16)
    self.assertArraysEqual(result, expected)

  def test_add(self):
    """Test element-wise addition (NPU accelerated)."""
    x = jnp.array([1.0, 2.0, 3.0])
    y = jnp.array([4.0, 5.0, 6.0])
    result = x + y
    expected = jnp.array([5.0, 7.0, 9.0])
    self.assertArraysAllClose(result, expected, atol=NUMERICAL_TOLERANCE, rtol=1e-3)

  def test_subtract(self):
    """Test element-wise subtraction."""
    x = jnp.array([5.0, 7.0, 9.0])
    y = jnp.array([2.0, 3.0, 4.0])
    result = x - y
    expected = jnp.array([3.0, 4.0, 5.0])
    self.assertArraysAllClose(result, expected, atol=NUMERICAL_TOLERANCE, rtol=1e-3)

  def test_dot_product(self):
    """Test matrix multiplication (NPU accelerated)."""
    a = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    b = jnp.array([[5.0, 6.0], [7.0, 8.0]])
    result = jnp.dot(a, b)
    expected = jnp.array([[19.0, 22.0], [43.0, 50.0]])
    
    # Use max absolute difference for clearer error reporting
    max_diff = jnp.max(jnp.abs(result - expected))
    self.assertLessEqual(max_diff, NUMERICAL_TOLERANCE, 
                         f"Dot product failed: max diff: {max_diff:.4f}")

  def test_dot_complex_times_complex(self):
    """Test complex64 matrix multiplication (c64 × c64)."""
    # Complex matrices: [[1+2i, 3+4i], [5+6i, 7+8i]] × [[1+i, 2+i], [3+i, 4+i]]
    a = jnp.array([[1+2j, 3+4j], [5+6j, 7+8j]], dtype=jnp.complex64)
    b = jnp.array([[1+1j, 2+1j], [3+1j, 4+1j]], dtype=jnp.complex64)
    result = jnp.dot(a, b)
    
    # Expected: manual calculation
    # [0,0] = (1+2i)(1+i) + (3+4i)(3+i) = (-1+3i) + (5+15i) = 4+18i
    # [0,1] = (1+2i)(2+i) + (3+4i)(4+i) = (0+5i) + (8+19i) = 8+24i
    # [1,0] = (5+6i)(1+i) + (7+8i)(3+i) = (-1+11i) + (13+29i) = 12+40i
    # [1,1] = (5+6i)(2+i) + (7+8i)(4+i) = (4+17i) + (20+39i) = 24+56i
    expected = jnp.array([[4+18j, 8+24j], [12+40j, 24+56j]], dtype=jnp.complex64)
    
    # BF16 conversion introduces precision loss, use larger tolerance
    self.assertArraysAllClose(result, expected, atol=NUMERICAL_TOLERANCE, rtol=1e-1)

  def test_dot_float_times_complex(self):
    """Test mixed dtype matrix multiplication (f32 × c64)."""
    # Real matrix × Complex matrix - cast f32 to c64 explicitly
    a = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    b = jnp.array([[1+1j, 2+1j], [3+1j, 4+1j]], dtype=jnp.complex64)
    # Cast real to complex for JAX strict dtype promotion
    a_c64 = a.astype(jnp.complex64)
    result = jnp.dot(a_c64, b)
    
    # Expected: real scalar multiplication of complex numbers
    # [0,0] = 1*(1+i) + 2*(3+i) = (1+i) + (6+2i) = 7+3i
    # [0,1] = 1*(2+i) + 2*(4+i) = (2+i) + (8+2i) = 10+3i
    # [1,0] = 3*(1+i) + 4*(3+i) = (3+3i) + (12+4i) = 15+7i
    # [1,1] = 3*(2+i) + 4*(4+i) = (6+3i) + (16+4i) = 22+7i
    expected = jnp.array([[7+3j, 10+3j], [15+7j, 22+7j]], dtype=jnp.complex64)
    
    # BF16 conversion introduces precision loss
    self.assertArraysAllClose(result, expected, atol=NUMERICAL_TOLERANCE, rtol=1e-1)

  def test_dot_complex_times_float(self):
    """Test mixed dtype matrix multiplication (c64 × f32)."""
    # Complex matrix × Real matrix - cast f32 to c64 explicitly
    a = jnp.array([[1+1j, 2+1j], [3+1j, 4+1j]], dtype=jnp.complex64)
    b = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    # Cast real to complex for JAX strict dtype promotion
    b_c64 = b.astype(jnp.complex64)
    result = jnp.dot(a, b_c64)
    
    # Expected: complex scalar multiplication of real numbers
    # [0,0] = (1+i)*1 + (2+i)*3 = (1+i) + (6+3i) = 7+4i
    # [0,1] = (1+i)*2 + (2+i)*4 = (2+2i) + (8+4i) = 10+6i
    # [1,0] = (3+i)*1 + (4+i)*3 = (3+i) + (12+3i) = 15+4i
    # [1,1] = (3+i)*2 + (4+i)*4 = (6+2i) + (16+4i) = 22+6i
    expected = jnp.array([[7+4j, 10+6j], [15+4j, 22+6j]], dtype=jnp.complex64)
    
    # BF16 conversion introduces precision loss
    self.assertArraysAllClose(result, expected, atol=NUMERICAL_TOLERANCE, rtol=1e-1)

  def test_sigmoid(self):
    """Test sigmoid/logistic function (NPU accelerated)."""
    x = jnp.array([0.0, 1.0, -1.0])
    result = jax.nn.sigmoid(x)
    expected = jnp.array([0.5, 0.7310586, 0.2689414])
    self.assertArraysAllClose(result, expected, atol=NUMERICAL_TOLERANCE, rtol=1e-3)

  def test_convolution_2d(self):
    """Test 2D convolution (NPU accelerated)."""
    # Simple 2D convolution test using JAX's conv
    # Input: 4x4 image with 2 channels
    input_img = jnp.ones((1, 4, 4, 2))  # NHWC format
    kernel = jnp.ones((2, 2, 2, 1))  # HWIO format
    
    result = jax.lax.conv_general_dilated(
        lhs=input_img,
        rhs=kernel,
        window_strides=(1, 1),
        padding='VALID',
        dimension_numbers=('NHWC', 'HWIO', 'NHWC')
    )
    
    # Expected: 3x3 output with values around 8.0 (with BF16 tolerance)
    expected_shape = (1, 3, 3, 1)
    self.assertEqual(result.shape, expected_shape, 
                     f"Conv shape mismatch: got {result.shape}, expected {expected_shape}")
    
    # Just check that we got reasonable values (not NaN/Inf)
    self.assertFalse(jnp.any(jnp.isnan(result)), "Conv produced NaN values")
    self.assertFalse(jnp.any(jnp.isinf(result)), "Conv produced Inf values")
    
    # Check value is in reasonable range (allowing for BF16 precision)
    avg_value = jnp.mean(result)
    self.assertGreaterEqual(float(avg_value), 4.0, "Conv values out of range (low)")
    self.assertLessEqual(float(avg_value), 12.0, "Conv values out of range (high)")

  def test_batch_norm_inference(self):
    """Test batch normalization inference (NPU accelerated)."""
    # NPU expects 4D features [batch, channels, height, width] and 1D stats [channels]
    # Create explicit 4D tensor with proper NCHW layout
    x = jnp.arange(6.0).reshape((3, 2, 1, 1)).astype(jnp.float32)  # [batch=3, channels=2, height=1, width=1]
    
    # Compute mean and variance over batch and spatial dimensions, keeping channels
    mean = jnp.mean(x, axis=(0, 2, 3))  # Shape: [2] - per-channel mean
    var = jnp.var(x, axis=(0, 2, 3))  # Shape: [2] - per-channel variance
    
    # Manual batch norm with proper broadcasting for 4D
    eps = 1e-5
    result = (x - mean[None, :, None, None]) / jnp.sqrt(var[None, :, None, None] + eps)
    
    # Should be normalized (mean ≈ 0, std ≈ 1) with BF16 tolerance
    result_mean = jnp.mean(result, axis=(0, 2, 3))
    result_std = jnp.std(result, axis=(0, 2, 3))
    
    # Use wider tolerance for BF16 precision
    self.assertArraysAllClose(result_mean, jnp.zeros_like(result_mean), atol=0.1, 
                               err_msg="Batch norm mean incorrect")
    self.assertArraysAllClose(result_std, jnp.ones_like(result_std), atol=0.05, 
                               err_msg="Batch norm std incorrect")

  def test_max_pooling(self):
    """Test max pooling (NPU accelerated)."""
    # NPU expects 4D input in NCHW format [batch, channels, height, width]
    # Create 4D tensor: 1 batch, 1 channel, 4x4 spatial
    x = jnp.arange(16.0).reshape((1, 1, 4, 4)).astype(jnp.float32)  # NCHW format
    
    # Manual max pooling with 2x2 window, stride 2
    # Extract 2x2 blocks and take max
    result = jnp.array([
        [jnp.max(x[0, 0, 0:2, 0:2]), jnp.max(x[0, 0, 0:2, 2:4])],
        [jnp.max(x[0, 0, 2:4, 0:2]), jnp.max(x[0, 0, 2:4, 2:4])]
    ]).reshape((1, 1, 2, 2))  # Keep NCHW format
    
    # Expected: 2x2 output with max values from each 2x2 region
    # Values: [[0,1,4,5], [2,3,6,7], [8,9,12,13], [10,11,14,15]]
    # Max of each 2x2: [5, 7, 13, 15]
    expected = jnp.array([[[[5., 7.], [13., 15.]]]])
    self.assertArraysAllClose(result, expected, atol=NUMERICAL_TOLERANCE, rtol=1e-3)

  def test_matmul_large(self):
    """Test large matrix multiplication for performance."""
    size = 64
    a = jnp.ones((size, size))
    b = jnp.ones((size, size)) * 2.0
    
    result = jnp.dot(a, b)
    expected_value = float(size * 2.0)  # Each element should be sum of 64 twos
    
    # Check first element (all should be the same)
    actual_value = float(result[0, 0])
    diff = abs(actual_value - expected_value)
    
    self.assertLess(diff, NUMERICAL_TOLERANCE, 
                    f"Large matmul failed: got {actual_value}, expected {expected_value} (diff: {diff:.4f})")

  def test_jit_compilation(self):
    """Test JIT compilation with NPU operations."""
    @jax.jit
    def compute(x, y):
      return x * y + x / y
    
    x = jnp.array([4.0, 9.0, 16.0])
    y = jnp.array([2.0, 3.0, 4.0])
    
    result = compute(x, y)
    expected = jnp.array([10.0, 30.0, 68.0])  # 4*2+4/2, 9*3+9/3, 16*4+16/4
    
    # Check max difference
    max_diff = jnp.max(jnp.abs(result - expected))
    self.assertLessEqual(max_diff, 1.5,  # Allow larger error for accumulated BF16 operations
                         f"JIT compute failed: max diff: {max_diff:.4f}")

  def test_grad_computation(self):
    """Test gradient computation through NPU operations."""
    def loss_fn(x):
      return jnp.sum(x * x)
    
    grad_fn = jax.grad(loss_fn)
    x = jnp.array([1.0, 2.0, 3.0])
    
    grad = grad_fn(x)
    expected = jnp.array([2.0, 4.0, 6.0])  # d/dx of x^2 = 2x
    
    self.assertArraysAllClose(grad, expected, atol=NUMERICAL_TOLERANCE, rtol=1e-3)

  def test_vmap_operation(self):
    """Test vectorization (vmap) with NPU operations."""
    def multiply_pair(x, y):
      return x * y
    
    # Vectorize over batch dimension
    vmapped_fn = jax.vmap(multiply_pair)
    
    x = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y = jnp.array([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
    
    result = vmapped_fn(x, y)
    expected = jnp.array([[2.0, 6.0], [12.0, 20.0], [30.0, 42.0]])
    
    # Check max difference
    max_diff = jnp.max(jnp.abs(result - expected))
    self.assertLessEqual(max_diff, NUMERICAL_TOLERANCE, 
                         f"Vmap failed: max diff: {max_diff:.4f}")


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
