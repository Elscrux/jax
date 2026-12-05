# Namespace package for JAX plugins
# See: https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/#using-naming-convention
__path__ = __import__('pkgutil').extend_path(__path__, __name__)
