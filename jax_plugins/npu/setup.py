from setuptools import setup, find_namespace_packages

package_name = "jax_plugins.npu"

packages = find_namespace_packages(
    include=[
        package_name,
        f"{package_name}.*",
    ]
)

setup(
    name='jax-npu-pjrt',
    version='0.1.0',
    description="JAX XLA PJRT Plugin for Q.ANT NPUs",
    author="Nick Poser",
    author_email="nick.poser@student.kit.edu",
    packages=packages,
    include_package_data=True,
    package_data={package_name: ['*.so']},
    entry_points={
        'jax_plugins': [
            f"npu = {package_name}",
        ],
    },
)