"""JAX plugin for NPU backend using OpenXLA PJRT."""

import os
import jax._src.xla_bridge as xb


def initialize():
  """Register the NPU plugin with JAX."""
  # Path to the compiled plugin shared library
  plugin_path = os.path.join(
      os.path.dirname(__file__),
      'pjrt_c_api_myplugin_plugin.so'
  )
  
  # Register plugin with priority (higher = preferred)
  # Use 'npu' as the platform name to match the entry point
  xb.register_plugin('npu', priority=1000, library_path=plugin_path, options=None)